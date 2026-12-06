import logging
import uuid
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, override

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    BaseMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from opendatasci._utils.graph_utils import is_interrupt_state_snapshot
from opendatasci._utils.message_utils import (
    get_final_ai_message,
    get_message_text_content,
    is_final_ai_message,
    to_text_content_blocks,
)
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci._utils.streaming_utils import format_stream_error
from opendatasci.agents.chat_history import ChatHistoryBuilder
from opendatasci.agents.graphs import AgentCompiledGraph, AgentGraphFactory
from opendatasci.agents.interrupts import InterruptKind
from opendatasci.agents.nodes import SynchronizationNode
from opendatasci.agents.states import AgentState
from opendatasci.communication.base import BaseCrossSessionCommunicationManager, new_agent_id
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.memory.chat_memory import ChatHistoryCompactor
from opendatasci.memory.messages import (
    AgentToAgentMessage,
    MessageOrigin,
    TaskMessage,
    UserMessage,
)
from opendatasci.memory.turn_memory import TurnRewinder
from opendatasci.models.factory import (
    _RetryRunnable,
    create_model,
    create_secondary_model,
    with_retry,
)
from opendatasci.prompts.builders import SystemContextBuilder
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseSandbox, BaseSandboxFactory
from opendatasci.sandbox.srt import SRTSandboxFactory
from opendatasci.session import BaseSessionManager, DesktopSessionManager
from opendatasci.skills import BaseSkillStore, DesktopSkillStore
from opendatasci.streaming import (
    AgentStreamEvent,
    AgentTurnStreamProcessor,
    ApprovalRequiredEvent,
    ErrorEvent,
    InputRequiredEvent,
    MessageEvent,
    ResponseEvent,
)
from opendatasci.tasks.base import BackgroundTaskManagerBase
from opendatasci.tasks.desktop_task_manager import BackgroundTaskManager, worker_outputs_dir
from opendatasci.tools.factory import (
    create_execution_mode_tools,
    create_plan_mode_tools,
    create_self_review_mode_tools,
)
from opendatasci.tools.mcp import MCPTool, discover_mcp_tools
from opendatasci.workspace.base import OPENDATASCI_DIRNAME, BaseWorkspace
from opendatasci.workspace.desktop import WORKSPACE_SKILLS_DIRNAME

logger = logging.getLogger(__name__)

AGENT_RECURSION_LIMIT: int = 1000


class Invocation(FrozenStrictBaseModel):
    """One message to fold into a single turn, alongside others.

    ``origin`` marks whether this is a background task's output
    (:attr:`MessageOrigin.TASK`), a message from another agent in the
    workspace (:attr:`MessageOrigin.AGENT`), or user-typed text
    (:attr:`MessageOrigin.USER`); each is rendered as a different message
    type so the model can tell them apart. ``content`` follows the same content-block shape as
    :attr:`~langchain_core.messages.BaseMessage.content` (a list of
    ``{"type": ..., ...}`` blocks), not a plain string.
    """

    content: list[dict[str, Any]]
    created_at: datetime
    origin: MessageOrigin = MessageOrigin.USER

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        origin: MessageOrigin = MessageOrigin.USER,
        created_at: datetime | None = None,
    ) -> "Invocation":
        """Build an Invocation from plain text."""
        return cls(
            content=to_text_content_blocks(text),
            created_at=created_at if created_at is not None else datetime.now(timezone.utc),
            origin=origin,
        )


class BaseOpenDataSciAgent(ABC):
    @abstractmethod
    def astream(
        self, invocation: Invocation | list[Invocation]
    ) -> AsyncIterator[AgentStreamEvent]: ...

    @abstractmethod
    def resume_with_input(self, answer: str) -> AsyncIterator[AgentStreamEvent]: ...

    @abstractmethod
    def resume_with_approval(self, approved: bool) -> AsyncIterator[AgentStreamEvent]: ...

    @abstractmethod
    def is_user_input_required(self) -> bool: ...

    @abstractmethod
    def is_approval_required(self) -> bool: ...

    @abstractmethod
    async def rewind_turn(self) -> None: ...

    @abstractmethod
    async def clear_chat_history(self) -> None: ...

    @abstractmethod
    async def compact_chat_history(self) -> str: ...

    @property
    @abstractmethod
    def task_manager(self) -> BackgroundTaskManagerBase: ...


class Agent(BaseOpenDataSciAgent):
    """Data science and machine learning conversational AI agent.

    Must be used as an async context manager; the sandbox is created on entry
    and closed on exit::

        async with Agent(...) as agent:
            async for event in agent.astream("analyse the data"):
                ...

    For most use cases prefer the :func:`create_agent` factory, which wires
    all dependencies from a file or directory path.

    Args:
        workspace: The workspace the agent operates on.
        session_id: Identifier for this session.  Generated automatically
            when omitted.
        agent_id: How other agents in the workspace address this one.  A new
            short ID (:func:`new_agent_id`) when omitted.
        cross_session_manager: The workspace's agent messaging; the agent binds
            it to its *agent_id*.  ``None`` disables messaging.
        context_store: Store that supplies dataset profiles and notes for the
            active workspace and persists the agent's plan across turns.  A
            desktop file-based store is created when omitted.
        skill_store: Registry that the agent queries to resolve named skills
            at runtime.  Defaults to a :class:`DesktopSkillStore` over the
            built-in skills, the workspace's own ``.opendatasci/skills/`` and
            the configured ``skills_directory``, in increasing precedence,
            offering only the skills available in the configured mode.
        background_task_manager: Tracks background tasks spawned via the ``task``
            tool.  Defaults to a file-backed :class:`BackgroundTaskManager`.
        session_manager: Tracks the session's conversation threads in the
            graph checkpointer; clearing the conversation creates a new
            thread.  Defaults to a file-backed :class:`DesktopSessionManager`.
        python_env: Desktop Python environment that code runs in and the agent can
            install packages into.  ``None`` (e.g. when serving agents remotely)
            disables package installation.
        sandbox_factory: Factory used to create the execution sandbox.
            The sandbox lifetime is tied to the agent's context manager scope.
            Defaults to :class:`SRTSandboxFactory`.
        checkpointer: Checkpoint backend for graph state.  Defaults to an
            in-memory store.
        tools: Full set of tools available to the agent.  Plan mode and
            self-review mode use this list minus worker-spawning tools.
            Override to restrict capabilities or inject custom tools.
        config: LLM provider and model settings.  Defaults to
            :class:`OpenDataSciConfig` with its built-in defaults.
    """

    def __init__(
        self,
        workspace: BaseWorkspace,
        context_store: BaseContextStore | None = None,
        skill_store: BaseSkillStore | None = None,
        background_task_manager: BackgroundTaskManagerBase | None = None,
        sandbox_factory: BaseSandboxFactory | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        tools: list[BaseTool] | None = None,
        session_id: str | None = None,
        session_manager: BaseSessionManager | None = None,
        config: OpenDataSciConfig | None = None,
        cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
        python_env: BasePythonEnv | None = None,
        agent_id: str | None = None,
    ) -> None:
        self.agent_id = agent_id or new_agent_id()
        self._workspace = workspace
        self._session_id = session_id or uuid.uuid4().hex
        self._config = (config or OpenDataSciConfig()).model_copy(deep=True)
        self._tools = tools
        # MCP tools are (re)discovered regularly rather than bound once at
        # startup — but only when the caller didn't hand us a fixed list.
        self._mcp_dynamic = tools is None
        self._non_mcp_tools: list[BaseTool] = []
        self._sandbox_factory = sandbox_factory or SRTSandboxFactory(
            command_timeout=self._config.desktop_code_exec_timeout, python_env=python_env
        )
        self._skill_store = skill_store or DesktopSkillStore(
            self._default_skill_directories(), mode=self._config.opendatasci_mode
        )
        self._background_task_manager = background_task_manager
        self._context_store = context_store
        self._session_manager = session_manager
        self._checkpointer = checkpointer
        self._cross_session_manager = (
            cross_session_manager.for_agent(self.agent_id)
            if cross_session_manager is not None
            else None
        )
        self._python_env = python_env

    def _default_skill_directories(self) -> list[Path]:
        """Built-in skills, then the workspace's own, then ``skills_directory``."""
        workspace_skills = (
            Path(self._workspace.get_reference()) / OPENDATASCI_DIRNAME / WORKSPACE_SKILLS_DIRNAME
        )
        directories = [self._config.builtin_skills_directory, workspace_skills]
        if self._config.skills_directory is not None:
            directories.append(self._config.skills_directory)
        return directories

    async def __aenter__(self) -> "Agent":
        self._exit_stack = AsyncExitStack()

        if self._context_store is None:
            workspace_path = Path(self._workspace.get_reference())
            self._context_store = DesktopContextStore(workspace_path=workspace_path)
        if self._background_task_manager is None:
            self._background_task_manager = BackgroundTaskManager(
                output_root=worker_outputs_dir(self._config.opendatasci_mode)
            )
        if self._session_manager is None:
            self._session_manager = DesktopSessionManager(
                workspace_path=Path(self._workspace.get_reference()),
                session_id=self._session_id,
            )
        self._thread_id = await self._session_manager.get_or_create_thread()
        checkpointer = self._checkpointer or MemorySaver()
        self._checkpointer_instance = checkpointer
        if self._cross_session_manager is not None:
            await self._exit_stack.enter_async_context(self._cross_session_manager)

        self._llm: BaseChatModel = create_model(self._config)
        self._summarizer_llm: BaseChatModel = create_secondary_model(self._config)

        self._sandbox: BaseSandbox = await self._exit_stack.enter_async_context(
            self._sandbox_factory.create(workspace=self._workspace.get_reference())
        )

        if self._tools is None:
            self._non_mcp_tools = create_execution_mode_tools(
                self._workspace,
                self._sandbox,
                self._context_store,
                self._sandbox_factory,
                session_id=self._session_id,
                skill_store=self._skill_store,
                datasci_config=self._config,
                background_task_manager=self._background_task_manager,
                cross_session_manager=self._cross_session_manager,
                python_env=self._python_env,
            )
            mcp_tools = (
                await discover_mcp_tools(self._config.mcp_servers)
                if self._config.mcp_servers
                else []
            )
            self._tools = [*self._non_mcp_tools, *mcp_tools]

        self._tools_in_plan_mode: list[BaseTool] = create_plan_mode_tools(self._tools)
        self._tools_in_self_review_mode: list[BaseTool] = create_self_review_mode_tools(self._tools)

        self._llm_with_tools: _RetryRunnable = with_retry(self._llm.bind_tools(self._tools))
        self._llm_with_tools_plan: _RetryRunnable = with_retry(
            self._llm.bind_tools(self._tools_in_plan_mode)
        )
        self._llm_with_tools_self_review: _RetryRunnable = with_retry(
            self._llm.bind_tools(self._tools_in_self_review_mode)
        )

        self._system_context_builder = SystemContextBuilder(
            config=self._config, agent_messaging=self._cross_session_manager is not None
        )
        self._chat_history_builder = ChatHistoryBuilder(
            summarizer_llm=self._summarizer_llm,
            loop_compactor_llm=self._llm,
            autocompaction_threshold=self._config.autocompaction_threshold,
            context_store=self._context_store,
            session_id=self._session_id,
        )
        self._synchronization_node = SynchronizationNode(
            background_task_manager=self._background_task_manager,
            cross_session_manager=self._cross_session_manager,
        )

        self._graph: AgentCompiledGraph = self._build_graph(checkpointer)
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self._exit_stack.aclose()

    @property
    def task_manager(self) -> BackgroundTaskManagerBase:
        """The task manager tracking this agent's background (``task``, ``run_mode="background"``) work.

        Exposed so a caller driving this agent (the TUI, or a hosted-service
        equivalent) can watch for background-task completions via
        :meth:`BackgroundTaskManagerBase.listen_task_updates`.
        """
        return self._background_task_manager  # type: ignore[return-value]

    @property
    def cross_session_manager(self) -> BaseCrossSessionCommunicationManager | None:
        """How this agent reaches the other agents in its workspace, if it can.

        Exposed so a caller driving this agent (the TUI) can start a turn when
        another agent's message arrives while this one is idle; mid-turn,
        the agent picks messages up on its own.
        """
        return self._cross_session_manager

    @property
    def _graph_config(self) -> RunnableConfig:
        return self._thread_config(self._thread_id)

    async def _refresh_thread(self) -> uuid.UUID:
        """Re-read the session's current thread, which another process may have changed."""
        self._thread_id = await self._session_manager.get_or_create_thread()  # type: ignore[union-attr]
        return self._thread_id

    @property
    def graph(self) -> AgentCompiledGraph:
        return self._graph

    def _get_active_llm_with_tools(self, state: AgentState) -> _RetryRunnable:
        if state.is_self_review_mode:
            return self._llm_with_tools_self_review
        if state.is_plan_mode:
            return self._llm_with_tools_plan
        return self._llm_with_tools

    def _build_system_context(self, state: AgentState) -> list[SystemMessage]:
        return self._system_context_builder.build(
            active_skills=state.active_skills,
            active_skill_files=state.active_skill_files,
            is_plan_mode=state.is_plan_mode,
            is_self_review_mode=state.is_self_review_mode,
        )

    async def _discover_mcp_tools(self) -> None:
        """Re-discover MCP tools and rebind them if the available set changed.

        Called at the start of every turn, not just once at startup — a
        server can enable or disable tools between turns, so discovery has
        to happen regularly to pick that up. A no-op when the caller
        supplied a fixed ``tools=`` list or no MCP servers are configured.
        A failed discovery pass logs and keeps the previous tool set rather
        than breaking the turn.
        """
        if not self._mcp_dynamic or not self._config.mcp_servers:
            return
        try:
            mcp_tools = await discover_mcp_tools(self._config.mcp_servers)
        except Exception:
            logger.exception("Failed to discover MCP tools; keeping the previous set")
            return

        assert self._tools is not None  # set in __aenter__ before any turn can run
        current_names = {t.name for t in self._tools if isinstance(t, MCPTool)}
        new_names = {t.name for t in mcp_tools}
        if current_names == new_names:
            return

        self._tools = [*self._non_mcp_tools, *mcp_tools]
        self._tools_in_plan_mode = create_plan_mode_tools(self._tools)
        self._tools_in_self_review_mode = create_self_review_mode_tools(self._tools)
        self._llm_with_tools = with_retry(self._llm.bind_tools(self._tools))
        self._llm_with_tools_plan = with_retry(self._llm.bind_tools(self._tools_in_plan_mode))
        self._llm_with_tools_self_review = with_retry(
            self._llm.bind_tools(self._tools_in_self_review_mode)
        )
        self._graph = self._build_graph(self._checkpointer_instance)

    def _build_graph(self, checkpointer: BaseCheckpointSaver[Any] | None) -> AgentCompiledGraph:
        return AgentGraphFactory(
            get_llm_with_tools=self._get_active_llm_with_tools,
            tools=self._tools,  # type: ignore[arg-type]
            build_system_context=self._build_system_context,
            chat_history_builder=self._chat_history_builder,
            checkpointer=checkpointer,
            synchronization_node=self._synchronization_node,
        ).build()

    @classmethod
    def _message_from_invocation(cls, item: Invocation) -> BaseMessage:
        match item.origin:
            case MessageOrigin.USER:
                return UserMessage(content=item.content, created_at=item.created_at)
            case MessageOrigin.TASK:
                return TaskMessage(content=item.content, created_at=item.created_at)
            case MessageOrigin.AGENT:
                return AgentToAgentMessage(content=item.content, created_at=item.created_at)
            case _:
                raise ValueError(f"Invocation.origin={item.origin!r} is not valid for astream()")

    @classmethod
    def _prepare_batch_messages(cls, items: list[Invocation]) -> list[BaseMessage]:
        return [cls._message_from_invocation(item) for item in items]

    def _thread_config(self, thread_id: Any) -> RunnableConfig:
        return {
            "recursion_limit": AGENT_RECURSION_LIMIT,
            "configurable": {"thread_id": str(thread_id)},
        }

    @classmethod
    def _pending_interrupt_value(cls, graph_state: Any) -> dict[str, Any] | None:
        if not is_interrupt_state_snapshot(graph_state):
            return None
        return graph_state.tasks[0].interrupts[0].value  # type: ignore[no-any-return]

    @classmethod
    def _is_approval_interrupt(cls, intr_value: dict[str, Any]) -> bool:
        return (
            isinstance(intr_value, dict)
            and intr_value.get("kind") == InterruptKind.APPROVAL_REQUIRED
        )

    def _require_pending_interrupt(self, *, approval: bool) -> None:
        intr_value = self._pending_interrupt_value(self._graph.get_state(self._graph_config))
        if intr_value is None:
            raise RuntimeError(
                "no interrupt is currently pending; call astream() to run a turn instead"
            )
        is_approval = self._is_approval_interrupt(intr_value)
        if is_approval != approval:
            expected = "resume_with_approval()" if is_approval else "resume_with_input()"
            raise RuntimeError(f"a different kind of input is pending; call {expected} instead")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @override
    async def astream(
        self, invocation: Invocation | list[Invocation]
    ) -> AsyncIterator[AgentStreamEvent]:
        """Stream a response to *invocation*, yielding :class:`AgentStreamEvent` objects.

        Starts (or continues) a turn. A list of :class:`Invocation` is **not**
        several separate requests — it is one request whose items are all folded
        into a single turn, producing exactly one response.

        Each item's :attr:`~Invocation.origin` decides how it's rendered:
        :attr:`MessageOrigin.TASK` becomes a :class:`TaskMessage`,
        :attr:`MessageOrigin.USER` (the default) becomes a :class:`UserMessage`.
        A caller that already drained its own task manager (e.g. one backed by
        an external queue/broker) can build ``Invocation``s with
        ``origin=MessageOrigin.TASK`` itself and pass them in here directly,
        ahead of any user text — the same channel user input travels through,
        just tagged differently. This method does not drain :attr:`task_manager`
        on its own at turn start — a background task's result reaches the
        model either through a caller-supplied item like this, or through the
        agent's own mid-turn draining once a tool call returns, never both.

        Raises :class:`RuntimeError` if the agent is currently paused awaiting a
        response to an :class:`~opendatasci.streaming.InputRequiredEvent` or
        :class:`~opendatasci.streaming.ApprovalRequiredEvent` — resume it with
        :meth:`resume_with_input` or :meth:`resume_with_approval` instead.
        """
        if self.is_user_input_required():
            raise RuntimeError(
                "the agent is awaiting a response to a pending question or approval "
                "request; call resume_with_input() or resume_with_approval() instead"
            )
        await self._discover_mcp_tools()
        thread_id = await self._refresh_thread()
        config = self._thread_config(thread_id)
        items = invocation if isinstance(invocation, list) else [invocation]

        graph_input: Any = {
            "messages": type(self)._prepare_batch_messages(items),
            "active_skills": [],
            "active_skill_files": [],
            "is_plan_mode": False,
            "is_self_review_mode": False,
        }

        async for event in self._stream_turn(graph_input, thread_id, config):
            yield event

    @override
    async def resume_with_input(self, answer: str) -> AsyncIterator[AgentStreamEvent]:
        """Answer a pending :class:`~opendatasci.streaming.InputRequiredEvent` with *answer*.

        Raises :class:`RuntimeError` if the agent isn't currently paused on a
        free-text/choice question.
        """
        self._require_pending_interrupt(approval=False)
        thread_id = await self._refresh_thread()
        config = self._thread_config(thread_id)
        async for event in self._stream_turn(Command(resume=answer), thread_id, config):
            yield event

    @override
    async def resume_with_approval(self, approved: bool) -> AsyncIterator[AgentStreamEvent]:
        """Answer a pending :class:`~opendatasci.streaming.ApprovalRequiredEvent` with *approved*.

        Raises :class:`RuntimeError` if the agent isn't currently paused on a
        command-approval request.
        """
        self._require_pending_interrupt(approval=True)
        thread_id = await self._refresh_thread()
        config = self._thread_config(thread_id)
        async for event in self._stream_turn(Command(resume=approved), thread_id, config):
            yield event

    @override
    def is_user_input_required(self) -> bool:
        """True iff the agent is paused awaiting the user's answer to a pending question or approval request."""
        return is_interrupt_state_snapshot(self._graph.get_state(self._graph_config))

    @override
    def is_approval_required(self) -> bool:
        """True iff the pending request is a command approval, answered with :meth:`resume_with_approval`."""
        intr_value = self._pending_interrupt_value(self._graph.get_state(self._graph_config))
        return intr_value is not None and self._is_approval_interrupt(intr_value)

    async def _stream_turn(
        self, graph_input: Any, thread_id: Any, config: RunnableConfig
    ) -> AsyncIterator[AgentStreamEvent]:
        processor = AgentTurnStreamProcessor()

        try:
            async for event in self._graph.astream_events(graph_input, version="v2", config=config):
                for stream_event in processor.process_event(event):  # type: ignore[arg-type]
                    if not isinstance(stream_event, MessageEvent):
                        yield stream_event
        except Exception as exc:
            yield ErrorEvent(content=format_stream_error(exc))
            return

        graph_state = self._graph.get_state(config)
        intr_value = self._pending_interrupt_value(graph_state)
        if intr_value is not None:
            if self._is_approval_interrupt(intr_value):
                yield ApprovalRequiredEvent(
                    command=intr_value["command"],
                    description=intr_value["description"],
                    heads_up=intr_value["heads_up"],
                )
            else:
                yield InputRequiredEvent(
                    content=intr_value["question"],
                    choices=intr_value["choices"],
                )
            return

        completed_turn_messages = graph_state.values["messages"]
        final_ai_msg = get_final_ai_message(completed_turn_messages)
        final_response = get_message_text_content(final_ai_msg).strip()

        # A clear_chat_history() issued while this turn was streaming created
        # a new thread; summarizing the cleared turn would leak it back in.
        if thread_id == await self._session_manager.get_current_thread():  # type: ignore[union-attr]
            self._chat_history_builder.schedule_turn_summarization(completed_turn_messages)

        yield ResponseEvent(content=final_response)

    @override
    async def rewind_turn(self) -> None:
        """Remove the last turn from the conversation history."""
        snapshot = await self._graph.aget_state(self._graph_config)
        ongoing_turn_messages = snapshot.values.get("messages", [])
        if not ongoing_turn_messages:
            return
        self._chat_history_builder.cancel_pending_tasks()
        rewinder = TurnRewinder()
        kept_messages = rewinder.rewind_last_turn(ongoing_turn_messages)
        removed = ongoing_turn_messages[len(kept_messages) :]
        if removed:
            self._graph.update_state(
                self._graph_config,
                {"messages": [RemoveMessage(id=msg.id) for msg in removed]},
            )

    @override
    async def clear_chat_history(self) -> None:
        """Clear all conversation context.

        Drops the conversation history, turn summaries, compaction, active
        skills, mode flags, and any pending interrupt by starting a fresh
        checkpointer thread; cancels any in-flight turn summarization; and
        deletes the session's persisted plan so it is no longer recalled.
        """
        self._chat_history_builder.cancel_pending_tasks()
        self._thread_id = await self._session_manager.create_thread()  # type: ignore[union-attr]
        if self._context_store is not None:
            await self._context_store.clear_plans(self._session_id)

    @override
    async def compact_chat_history(self) -> str:
        """Fold the rolling turn summaries into a single compaction summary.

        Includes any existing compaction, all turn summaries, and the current
        completed turn (if any) in the compaction context. Clears turn summaries
        and replaces any existing compaction with the new one. An ongoing (incomplete)
        turn is left untouched.

        Returns the compaction text, or a placeholder when there is nothing to compact.
        """
        snapshot = self._graph.get_state(self._graph_config)
        turn_summaries = snapshot.values.get("turn_summaries", [])
        existing_compaction = snapshot.values.get("chat_history_compaction", None)
        current_messages = snapshot.values.get("messages", [])

        # Include the current turn only when it is complete.
        completed_messages = (
            current_messages
            if current_messages and is_final_ai_message(current_messages[-1])
            else []
        )

        compactor = ChatHistoryCompactor(self._llm)
        try:
            compaction_summary = await compactor.compact(
                existing_compaction=existing_compaction,
                turn_summaries=turn_summaries,
                completed_messages=completed_messages,
            )
        except ValueError:
            return "(no conversation to compact)"

        self._chat_history_builder.cancel_pending_tasks()
        updates: dict[str, Any] = {
            "turn_summaries": [],
            "chat_history_compaction": compaction_summary,
        }
        if completed_messages:
            updates["messages"] = [RemoveMessage(id=msg.id) for msg in completed_messages]
        self._graph.update_state(self._graph_config, updates)
        return compaction_summary.content
