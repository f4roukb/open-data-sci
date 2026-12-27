"""Task tools: spawn worker subtasks (``task``) and manage background tasks
(``check_task``, ``list_tasks``, ``stop_task``, ``monitor_task``).
"""

import asyncio
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Awaitable, Callable, ClassVar, override
from uuid import UUID

from annotated_types import MaxLen, MinLen
from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables.config import RunnableConfig, ensure_config
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from opendatasci.agents.workers import WorkerAgent
from opendatasci.communication.base import BaseCrossSessionCommunicationManager, new_agent_id
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.subagents import TASK_TOOL_NAME
from opendatasci.prompts.prompt_templates import WORKER_SYSTEM_PROMPT
from opendatasci.sandbox.base import BaseStatelessSandboxFactory
from opendatasci.skills import BaseSkillStore
from opendatasci.tasks.base import (
    BackgroundTaskRecord,
    BackgroundTaskStatus,
    BaseBackgroundTaskManager,
    RunMode,
)
from opendatasci.tools.base import OpenDataSciBaseTool, ToolOutputQueue, desktop_tool_outputs_inbox
from opendatasci.tools.shared import create_shared_tools
from opendatasci.workspace.base import BaseWorkspace

logger = logging.getLogger(__name__)


class TaskTool(OpenDataSciBaseTool):
    """Spawn parallel worker agents to execute independent subtasks."""

    class TaskDetails(BaseModel):
        """Everything a worker needs to run a single subtask to completion."""

        subtask: str
        """Specific, self-contained subtask with all context the worker needs."""
        summary: str
        """3-4 word status label (e.g. ``'Shapiro-Wilk on age'``)."""
        skill: str | None = None
        """Optional skill profile to preload before the subtask runs
        (e.g. ``'data-science'``, ``'machine-learning'``). ``None`` = no skill."""

    class CallArgs(BaseModel):
        subtasks: Annotated[list["TaskTool.TaskDetails"], MinLen(1), MaxLen(3)]
        summary: str
        communication: str | None = None
        run_mode: RunMode = RunMode.FOREGROUND

    TOOL_NAME: ClassVar[str] = TASK_TOOL_NAME
    name: str = TOOL_NAME
    description: str = """
Spawn 1-3 independent workers to execute narrow, concrete subtasks.

Workers are fully isolated: no shared state, no conversation history, no context from
other subtasks. Each subtask runs to completion independently before results are collected.
They can run commands, work with files, load skills and search the web, but not work in
notebooks, install packages or ask the user anything: do that yourself before you delegate.

# When to use this tool
- For specific, orthogonal actions with a clearly defined outcome that can run concurrently:
  e.g. "Run Shapiro-Wilk on `age`", "Investigate the distribution of `revenue`".
- When the task has already been planned and workers execute individual, independent steps.

# When NOT to use this tool
- When one subtask's result informs another — workers cannot pass data to each other.
- For broad exploration or re-planning — workers execute, they don't strategise.
- For a single task: just execute directly; one worker adds latency with no benefit.

# How to use this tool
- Write every subtask description as fully self-contained: include dataset names,
  variable names, target columns, and any context the worker needs from the conversation.
- Assign a ``skill`` when the subtask benefits from domain-specific guidance.
- Assign a ``run_mode``:

  # When to use "background"
  - You don't need the result right away and can keep helping the user with
    something else in the meantime.
  - The subtask is expected to take a while (heavy training runs, large-scale
    data processing, anything that would otherwise stall the conversation).

  # When to use "foreground" (default)
  - You need the result before you can proceed with anything else.
  - The subtask is quick — scheduling overhead outweighs the benefit.

  ``"background"`` schedules each subtask in the background and returns immediately
  with one task ID per subtask instead of blocking on completion. Rather than polling,
  register a `monitor_task` for a pattern you expect to see (e.g. a completion marker
  or error) to be notified the moment it shows up; use `check_task`/`list_tasks` to
  inspect a task on demand, and `stop_task` to stop one.

Args:
    subtasks:      1-3 subtask descriptors (see TaskDetails fields).
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Running three checks in parallel.").
    run_mode:      "foreground" to wait for and return the result; "background" to schedule
                   each subtask in the background and return its task ID immediately. Prefer
                   "background" for long-running work.
""".strip()

    args_schema: type[BaseModel] = CallArgs

    workspace: BaseWorkspace
    datasci_config: OpenDataSciConfig
    # The model workers run on.
    llm: BaseChatModel
    sandbox_factory: BaseStatelessSandboxFactory
    skill_store: BaseSkillStore
    background_task_manager: BaseBackgroundTaskManager
    # The session's folder, where workers' tools save their results too
    # (``None``: the session keeps nothing on this machine).
    session_temp_dir: Path | None
    cross_session_manager: BaseCrossSessionCommunicationManager | None = None
    # The MCP tools workers get, asked when each one starts.
    mcp_tools: Callable[[], list[BaseTool]] = lambda: []

    @staticmethod
    def _worker_id(task_id: UUID) -> str:
        # Short like every agent ID, and traceable to the background task.
        return task_id.hex[:8]

    async def _arun_one(
        self,
        idx: int,
        subtask: TaskDetails,
        task_id: UUID | None,
        outer_config: RunnableConfig,
    ) -> str:
        """Run a single worker subtask inside its own sandbox.

        *task_id* is the background task ID this worker is running under, or
        ``None`` when running in the foreground, where ``worker_timeout_seconds``
        limits it.
        """
        timeout = self.datasci_config.worker_timeout_seconds if task_id is None else None
        initial_skill = None
        if subtask.skill is not None:
            initial_skill = await self.skill_store.load(subtask.skill)
            if initial_skill is None:
                logger.warning("Subtask %d: skill %r not found", idx, subtask.skill)

        # asyncio only holds a weak reference to a scheduled task, so this set
        # keeps each emit() background task alive until it finishes running.
        pending_emit_tasks: set[asyncio.Task[None]] = set()

        def _on_emit_task_done(background_task: asyncio.Task[None]) -> None:
            pending_emit_tasks.discard(background_task)
            if background_task.cancelled():
                return
            exc = background_task.exception()
            if exc is not None:
                logger.warning("Subtask %d: dropped task_event/activity update: %r", idx, exc)

        def emit(event_type: str, content: str, metadata: dict[str, Any] | None = None) -> None:
            async def _emit() -> None:
                await adispatch_custom_event(
                    "task_event",
                    {
                        "task_idx": idx,
                        "event_type": event_type,
                        "content": content,
                        **(metadata or {}),
                    },
                    config=outer_config,
                )
                if task_id is not None and event_type == "task_tool_result":
                    output = (metadata or {}).get("output", "")
                    await self.background_task_manager.push_activity(
                        task_id, f"<tool>{content}</tool>\n<output>{output}</output>"
                    )

            background_task = asyncio.get_running_loop().create_task(_emit())
            pending_emit_tasks.add(background_task)
            background_task.add_done_callback(_on_emit_task_done)

        cancelled = False
        exc_info: BaseException | None = None

        async with self.sandbox_factory.create(
            workspace=self.workspace.get_reference(), session_temp_dir=self.session_temp_dir
        ) as worker_sandbox:
            worker_id = self._worker_id(task_id) if task_id is not None else new_agent_id()
            tool_outputs = ToolOutputQueue(
                desktop_tool_outputs_inbox(self.session_temp_dir, worker_id)
                if self.session_temp_dir is not None
                else None
            )
            tools = [
                *create_shared_tools(
                    self.workspace,
                    worker_sandbox,
                    self.skill_store,
                    tool_outputs,
                    self.session_temp_dir,
                    self.datasci_config.fetch_url_credentials,
                    agent_messaging=self.cross_session_manager is not None,
                    list_packages=True,
                ),
                *self.mcp_tools(),
            ]

            agent = WorkerAgent(
                tools=tools,
                llm=self.llm,
                provider=self.datasci_config.provider,
                disabled_tools=self.datasci_config.disabled_tools,
                # With messaging, the worker is an agent others can list and message.
                cross_session_manager=self.cross_session_manager,
                agent_id=worker_id,
                tool_outputs=tool_outputs,
            )
            emit("task_started", subtask.summary)

            try:
                async with asyncio.timeout(timeout) as time_limit:
                    return await agent.ainvoke(
                        subtask.subtask,
                        WORKER_SYSTEM_PROMPT,
                        on_event=emit,
                        initial_active_skills=[initial_skill] if initial_skill is not None else [],
                    )
            except TimeoutError as exc:
                exc_info = exc
                if not time_limit.expired():
                    raise
                return f"Error: worker stopped after {timeout:g} seconds, before it finished."
            except asyncio.CancelledError:
                cancelled = True
                raise
            except RuntimeError as exc:
                exc_info = exc
                return str(exc)
            except Exception as exc:
                exc_info = exc
                raise
            finally:
                if not cancelled:
                    emit("task_done", subtask.summary, {"success": exc_info is None})

    async def _run_to_completion(
        self,
        subtasks: list[TaskDetails],
        outer_config: RunnableConfig,
    ) -> str:
        results = await asyncio.gather(
            *[self._arun_one(i, t, None, outer_config) for i, t in enumerate(subtasks)],
            return_exceptions=True,
        )

        sections: list[str] = []
        for i, (subtask, result) in enumerate(zip(subtasks, results), 1):
            if isinstance(result, BaseException):
                logger.error(
                    "Worker %d (%s) failed: %s: %s",
                    i,
                    subtask.summary,
                    type(result).__name__,
                    result,
                )
                output = f"Error: worker failed — {type(result).__name__}: {result}"
            else:
                output = result
            sections.append(f"### WorkerAgent {i}: {subtask.subtask}\n\n{output}")
        return "\n\n---\n\n".join(sections)

    @override
    async def _arun(
        self,
        subtasks: Annotated[list[TaskDetails], MinLen(1), MaxLen(3)],
        summary: str,
        communication: str | None = None,
        run_mode: RunMode = RunMode.FOREGROUND,
        **kwargs: Any,
    ) -> str:
        outer_config = ensure_config()

        if run_mode == RunMode.BACKGROUND:
            scheduled: list[tuple[UUID, str]] = []
            for i, subtask in enumerate(subtasks):

                def _make_work(
                    i: int = i, subtask: "TaskTool.TaskDetails" = subtask
                ) -> Callable[[UUID], Awaitable[str]]:
                    async def _work(tid: UUID) -> str:
                        return await self._arun_one(i, subtask, tid, outer_config)

                    return _work

                task_id = await self.background_task_manager.submit_task(
                    _make_work(),
                    summary=subtask.summary,
                )
                scheduled.append((task_id, subtask.summary))
            lines = [f"Scheduled {len(scheduled)} background task(s):"]
            for tid, summary in scheduled:
                worker = (
                    f" (worker agent ID: {self._worker_id(tid)})"
                    if self.cross_session_manager is not None
                    else ""
                )
                lines.append(f"- task_id={tid} — {summary}{worker}")
            lines.append(
                "Use `check_task`/`list_tasks` to monitor, `stop_task` to stop any of them."
            )
            return "\n".join(lines)

        return await self._run_to_completion(subtasks, outer_config)


def create_task_tools(
    workspace: BaseWorkspace,
    datasci_config: OpenDataSciConfig,
    llm: BaseChatModel,
    sandbox_factory: BaseStatelessSandboxFactory,
    background_task_manager: BaseBackgroundTaskManager,
    skill_store: BaseSkillStore,
    session_temp_dir: Path | None,
    cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
    mcp_tools: Callable[[], list[BaseTool]] = lambda: [],
) -> list[BaseTool]:
    """Return the ``task`` tool — task creation only.

    Each spawned worker receives its own isolated sandbox created through
    *sandbox_factory* so that teardown is guaranteed on completion or error.
    Worker lifecycle events are dispatched directly into the calling graph's
    event stream via :func:`langchain_core.callbacks.manager.adispatch_custom_event`
    under the name ``"task_event"``, eliminating the need for side-channel queues.

    Args:
        workspace:       Workspace the workers operate on.
        datasci_config:  Its worker timeout, disabled tools, provider and
                         ``fetch_url`` credentials apply to the workers.
        llm:             Model the workers run on, of the config's provider.
        sandbox_factory: Factory used to create an isolated sandbox for each worker.
        background_task_manager:    Shared task manager used to submit and track background
                         (``run_mode="background"``) task runs. Callers should share
                         the same instance with :func:`create_task_management_tools`
                         so ``check_task``/``list_tasks``/``stop_task`` can see these tasks.
        skill_store:     Skill store shared across all spawned workers.
        cross_session_manager: The spawning agent's messaging, if any. Each worker
                         then runs as an agent of its own (``agent_type`` "worker", ID the
                         first 8 hex digits of its task ID) that other agents — including
                         other workers — can list and message.
        session_temp_dir: The session's temp folder (see
                         :func:`~opendatasci.tools.factory.create_agent_tools`),
                         which its workers share.
        mcp_tools:       Returns the MCP tools workers get, asked when each one starts.
    """
    return [
        TaskTool(
            workspace=workspace,
            datasci_config=datasci_config,
            llm=llm,
            sandbox_factory=sandbox_factory,
            skill_store=skill_store,
            background_task_manager=background_task_manager,
            session_temp_dir=session_temp_dir,
            cross_session_manager=cross_session_manager,
            mcp_tools=mcp_tools,
        )
    ]


def _isoformat(timestamp: float | None) -> str | None:
    return datetime.fromtimestamp(timestamp).isoformat() if timestamp is not None else None


def _record_to_dict(record: BackgroundTaskRecord) -> dict[str, Any]:
    data: dict[str, Any] = {
        "task_id": str(record.task_id),
        "summary": record.summary,
        "status": record.status.value,
        "created_at": _isoformat(record.created_at),
        "finished_at": _isoformat(record.finished_at),
        "activity": record.activity,
    }
    if record.status == BackgroundTaskStatus.COMPLETED:
        data["result"] = record.result
    elif record.status == BackgroundTaskStatus.FAILED:
        data["error"] = record.error
    return data


def _format_monitoring_logs(monitors: dict[UUID, str]) -> str:
    """Render a task's active monitors as one "Monitoring logs:" text block."""
    lines = ["Monitoring logs:"]
    lines.extend(
        f"- Monitor({monitor_id}) Matches regex: {pattern}"
        for monitor_id, pattern in monitors.items()
    )
    return "\n".join(lines) + "\n"


class CheckTaskTool(OpenDataSciBaseTool):
    """Check on a single previously scheduled background task."""

    class CallArgs(BaseModel):
        task_id: UUID

    TOOL_NAME: ClassVar[str] = "check_task"
    name: str = TOOL_NAME
    description: str = """
Check the status of a background task started with `run_mode="background"` (by `execute`,
`execute_notebook_cell` or `task`). Returns the task's summary, status, timestamps, its
activity log, and its active monitors (see `monitor_task`), plus its result or error once it
reaches a terminal state.

Args:
    task_id: The task ID returned when the background task was scheduled.
""".strip()

    args_schema: type[BaseModel] = CallArgs

    background_task_manager: BaseBackgroundTaskManager

    @override
    async def _arun(self, task_id: UUID, **kwargs: Any) -> str:
        record = await self.background_task_manager.get_task(task_id)
        if record is None:
            return f"No background task found with task_id={task_id}."
        data = _record_to_dict(record)
        monitors = await self.background_task_manager.list_task_monitors(task_id)
        data["monitors"] = _format_monitoring_logs(monitors)
        return json.dumps(data, indent=2, default=str)


class ListTasksTool(OpenDataSciBaseTool):
    """List previously scheduled background tasks, filtered by status."""

    class CallArgs(BaseModel):
        status_in: set[BackgroundTaskStatus] = Field(
            default_factory=lambda: {BackgroundTaskStatus.RUNNING}
        )
        show_monitors: bool = False

    TOOL_NAME: ClassVar[str] = "list_tasks"
    name: str = TOOL_NAME
    description: str = """
List background tasks started with `run_mode="background"` (by `execute`,
`execute_notebook_cell` or `task`), filtered by status. Returns task_id, summary, status,
and start time for each.

Args:
    status_in:         Set of statuses to include (e.g. {"running"}, {"completed", "failed"}).
                        Defaults to {"running"} — currently active background tasks.
    show_monitors:     Add each task's active monitors (see `monitor_task`) to its entry.
                        Defaults to False.
""".strip()

    args_schema: type[BaseModel] = CallArgs

    background_task_manager: BaseBackgroundTaskManager

    @override
    async def _arun(
        self,
        status_in: set[BackgroundTaskStatus] | None = None,
        show_monitors: bool = False,
        **kwargs: Any,
    ) -> str:
        status_in = status_in or {BackgroundTaskStatus.RUNNING}
        records = [
            r for r in await self.background_task_manager.list_tasks() if r.status in status_in
        ]
        if not records:
            return "No background tasks match the given status filter."

        entries = []
        for r in records:
            entry: dict[str, Any] = {
                "task_id": str(r.task_id),
                "summary": r.summary,
                "status": r.status.value,
                "started_at": _isoformat(r.created_at),
            }
            if show_monitors:
                monitors = await self.background_task_manager.list_task_monitors(r.task_id)
                entry["monitors"] = _format_monitoring_logs(monitors)
            entries.append(entry)
        return json.dumps(entries, indent=2, default=str)


class StopTaskTool(OpenDataSciBaseTool):
    """Stop a previously scheduled background task."""

    class CallArgs(BaseModel):
        task_id: UUID

    TOOL_NAME: ClassVar[str] = "stop_task"
    name: str = TOOL_NAME
    description: str = """
Stop a background task started with `run_mode="background"` (by `execute`,
`execute_notebook_cell` or `task`).

Stopping is best-effort: a worker deep inside a tool call may take a moment to unwind, and its
result is discarded once stopped.

Args:
    task_id: The task ID returned when the background task was scheduled.
""".strip()

    args_schema: type[BaseModel] = CallArgs

    background_task_manager: BaseBackgroundTaskManager

    @override
    async def _arun(self, task_id: UUID, **kwargs: Any) -> str:
        cancelled = await self.background_task_manager.cancel_task(task_id)
        if not cancelled:
            return f"No background task found with task_id={task_id}."
        return f"Stop requested for task_id={task_id}."


class MonitorTaskTool(OpenDataSciBaseTool):
    """Register regex monitors against a background task's activity log."""

    class CallArgs(BaseModel):
        task_id: UUID
        regex_patterns: Annotated[list[str], MinLen(1)]

    TOOL_NAME: ClassVar[str] = "monitor_task"
    name: str = TOOL_NAME
    description: str = """
Register one or more regex monitors against the activity log of a background task started
with `run_mode="background"` (by `execute`, `execute_notebook_cell` or `task`). Each monitor
fires exactly once: the first activity entry that matches its pattern triggers an update and
the monitor is then gone — call `monitor_task` again if you need to keep watching for that
pattern. Use `check_task`/`list_tasks` to see which monitors are currently active and their
IDs.

Each registered pattern gets its own monitor ID, even if the same regex is reused across
different tasks or across multiple calls on the same task.

Args:
    task_id:        The task ID returned when the background task was scheduled.
    regex_patterns: One or more regexes to watch for in the task's activity log.
""".strip()

    args_schema: type[BaseModel] = CallArgs

    background_task_manager: BaseBackgroundTaskManager

    @override
    async def _arun(self, task_id: UUID, regex_patterns: list[str], **kwargs: Any) -> str:
        try:
            monitor_ids = await self.background_task_manager.monitor_task(task_id, regex_patterns)
        except re.error as exc:
            return f"Invalid regex pattern: {exc}"
        if not monitor_ids:
            return f"No background task found with task_id={task_id}."
        lines = [f"Registered {len(monitor_ids)} monitor(s) on task_id={task_id}:"]
        lines.extend(
            f"- Monitor({monitor_id}) Matches regex: {pattern}"
            for monitor_id, pattern in zip(monitor_ids, regex_patterns)
        )
        return "\n".join(lines)


def create_task_management_tools(
    background_task_manager: BaseBackgroundTaskManager,
) -> list[BaseTool]:
    """Return the ``check_task``, ``list_tasks``, ``stop_task``, and ``monitor_task`` tools.

    *background_task_manager* must be the same instance passed to :func:`create_task_tools`
    so these tools can see the background tasks it schedules.
    """
    return [
        CheckTaskTool(background_task_manager=background_task_manager),
        ListTasksTool(background_task_manager=background_task_manager),
        StopTaskTool(background_task_manager=background_task_manager),
        MonitorTaskTool(background_task_manager=background_task_manager),
    ]
