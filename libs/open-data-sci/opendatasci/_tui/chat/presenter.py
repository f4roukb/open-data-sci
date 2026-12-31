"""_TurnPresenter — manages all UI state for a single agent-turn stream.

Extracted from ``CLIController.run_agent`` to reduce its complexity.
``CLIController`` creates one ``_TurnPresenter`` per turn, feeds it events,
and calls ``cleanup()`` in the ``finally`` block.
"""

import re
import time
from collections.abc import Mapping

from opendatasci._tui.adapter import (
    ActivityHandle,
    EphemeralHandle,
    MessageHandle,
    TurnStatusHandle,
    UIAdapter,
)
from opendatasci._tui.chat.tools_display import REGISTRY, ToolDisplay
from opendatasci.streaming.events import (
    ErrorEvent,
    ReasoningEvent,
    ResponseEvent,
    SubagentEvent,
    TaskDoneEvent,
    TokenEvent,
    ToolCallEvent,
    ToolCommunicationEvent,
    ToolResultEvent,
    UsageEvent,
)
from opendatasci.tasks.base import RunMode
from opendatasci.tools.tasks import TaskTool

# MCP tool names are namespaced as "mcp<5-hex-tag>__<original tool name>" (see
# opendatasci.tools.mcp._server_tag/_discover_server_tools) so two servers
# exposing a same-named tool never collide. That internal name is meaningless
# to a user, so it's reformatted into "MCP: <original tool name>" for display.
_MCP_TOOL_NAME_RE = re.compile(r"^mcp[0-9a-f]{5}__(.+)$")


def _format_mcp_tool_name(raw_name: str) -> str:
    """Turn a raw MCP tool name (snake_case or camelCase) into a display phrase.

    ``read_microsoft_docs`` and ``readMicrosoftDocs`` both become
    "Read microsoft docs": first word capitalized, the rest lowercased.
    """
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw_name).replace("_", " ").replace("-", " ")
    words = spaced.split()
    if not words:
        return raw_name
    return " ".join([words[0].capitalize(), *(word.lower() for word in words[1:])])


def apply_usage_event(event: UsageEvent, turn_status: TurnStatusHandle | None) -> None:
    """Push the context size from *event* onto *turn_status*, if present.

    Not a presenter method: it only touches the turn status handle passed in
    and has no dependency on any per-turn presenter state.
    """
    if turn_status is None:
        return

    input_tokens = event.input_tokens
    output_tokens = event.output_tokens

    context_tokens: int | None = None
    if input_tokens is not None or output_tokens is not None:
        context_tokens = int(input_tokens or 0) + int(output_tokens or 0)

    turn_status.update_context(context_tokens)


_THINKING = "Thinking"
_WRITING = "Writing"


class _TurnPresenter:
    """Manages what one turn shows: the agent's messages, its tools and what it is doing.

    Until the turn ends, something on screen is always live: the block of a
    running tool or, when there is none, the activity line (*activity* at first,
    then e.g. "Thinking"). A turn resumed after a pause is given the steps that
    were *running*, i.e. waiting for the user.

    With *show_tool_calls* off, every tool is shown like a ``show_tool_call=False``
    one (see ``ToolDisplay``): only its ``communication`` stays on screen, as plain
    text. The tool is named in the activity line, only while it runs, and its failure
    isn't shown: the agent deals with it. Otherwise workers in the foreground have
    their progress shown (the ``task`` block).

    Handlers that touch a ``MessageHandle`` are async, since its methods are.
    """

    def __init__(
        self,
        ui: UIAdapter,
        *,
        show_tool_calls: bool = False,
        activity: str = _THINKING,
        running: Mapping[str, str] | None = None,
    ) -> None:
        self._ui = ui
        self._show_tool_calls = show_tool_calls
        self._agent_msg: MessageHandle | None = None
        self._activity: ActivityHandle | None = None
        self._activity_label = ""
        self._reasoning_since: float | None = None
        # All by tool call id, until the tool's result: what each running tool is
        # doing, the live block of those that have one, and the update of the others.
        self._running: dict[str, str] = dict(running or {})
        self._blocks: dict[str, EphemeralHandle] = {}
        self._updates: dict[str, EphemeralHandle] = {}
        self._task_block: EphemeralHandle | None = None
        self._show_activity(activity)

    @property
    def running(self) -> dict[str, str]:
        """What each tool without a result yet is doing, by tool call id."""
        return self._running

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _show_activity(self, label: str) -> None:
        """Say *label* in the activity line, or remove the line when empty."""
        if label == self._activity_label:
            return
        if self._activity is not None:
            if self._reasoning_since is not None:
                elapsed = int(time.monotonic() - self._reasoning_since)
                self._activity.finish(f"Thought for {elapsed}s")
            else:
                self._activity.dismiss()
        self._reasoning_since = None
        self._activity_label = label
        self._activity = self._ui.add_activity(label) if label else None

    def _show_current_activity(self) -> None:
        """Name the first running tool that has no block, if any. Otherwise the agent
        is thinking, unless a block is live."""
        without_block = (text for id_, text in self._running.items() if id_ not in self._blocks)
        self._show_activity(next(without_block, "" if self._running else _THINKING))

    async def _finish_agent_message(self) -> None:
        """End the agent's current message, so its next text starts a new one."""
        if self._agent_msg is not None:
            await self._agent_msg.finish()
            self._agent_msg = None

    def _hides_status(self, tool_name: str) -> bool:
        """True when *tool_name*'s calls show only their communication."""
        if not self._show_tool_calls:
            return True
        tool_display = REGISTRY.get(tool_name)
        return tool_display is not None and not tool_display.show_tool_call

    @staticmethod
    def _make_label(tool_display: ToolDisplay | None, event: ToolCallEvent) -> str:
        if tool_display:
            return tool_display.label
        mcp_match = _MCP_TOOL_NAME_RE.match(event.tool)
        if mcp_match:
            return f"MCP: {_format_mcp_tool_name(mcp_match.group(1))}"
        return event.tool.replace("_", " ").title()

    # ── Event handlers ────────────────────────────────────────────────────────

    def handle_reasoning(self, event: ReasoningEvent) -> None:
        if self._activity_label in ("", _WRITING):
            self._show_activity(_THINKING)
        if self._reasoning_since is None:
            self._reasoning_since = time.monotonic()

    async def handle_token(self, event: TokenEvent) -> None:
        if self._agent_msg is None:
            self._show_activity("")
            self._agent_msg = self._ui.add_message("agent", "")
            self._show_activity(_WRITING)
        await self._agent_msg.append(event.content)

    def handle_tool_communication(self, event: ToolCommunicationEvent) -> None:
        if self._agent_msg is not None:
            return  # the agent's own text already says what it's doing
        call_id = event.tool_call_id
        block = self._blocks.get(call_id, self._updates.get(call_id))
        if block is not None:
            block.set_communication(event.content)
            return
        self._show_activity("")
        if self._hides_status(event.tool_name):
            update = self._ui.add_ephemeral_block(event.content, "", "")
            update.set_done()  # only text: the activity line below is what's live
            self._updates[call_id] = update
            self._show_current_activity()
        else:
            self._blocks[call_id] = self._ui.add_ephemeral_block(event.content, "…", "")

    async def handle_tool_call(self, event: ToolCallEvent) -> None:
        call_id = event.tool_call_id or ""
        block = self._blocks.get(call_id)
        label = self._make_label(REGISTRY.get(event.tool), event)
        self._running[call_id] = event.summary or label
        await self._finish_agent_message()

        in_background = event.args.get("run_mode") == RunMode.BACKGROUND
        if self._show_tool_calls and event.tool == TaskTool.TOOL_NAME and not in_background:
            communication = ""
            if block is not None:
                block.dismiss()
                communication = event.args.get("communication") or ""
            self._show_activity("")
            self._task_block = self._ui.add_task_block(communication, list(event.task_summaries))
            self._blocks[call_id] = self._task_block
        elif self._hides_status(event.tool):
            self._show_current_activity()
        elif block is not None:
            block.upgrade(label, event.summary)
        else:
            self._show_activity("")
            self._blocks[call_id] = self._ui.add_ephemeral_block("", label, event.summary)

    def handle_task_done(self, event: TaskDoneEvent) -> None:
        if self._task_block is not None and event.task_idx is not None:
            if event.success:
                self._task_block.mark_task_done(event.task_idx)
            else:
                self._task_block.mark_task_error(event.task_idx)

    def handle_subagent_event(self, event: SubagentEvent) -> None:
        if self._task_block is None or event.task_idx is None:
            return
        if event.event_type == "task_tool_call":
            tool_name = event.content
            tool_display = REGISTRY.get(tool_name)
            activity = event.summary
            if not activity:
                activity = tool_display.label if tool_display else tool_name
            self._task_block.update_task_activity(event.task_idx, activity)
        elif event.event_type == "task_tool_result":
            # Tool finished — drop the inline activity so the row reverts to the
            # worker's subtask summary while the LLM decides on the next step.
            self._task_block.update_task_activity(event.task_idx, "")

    def handle_tool_result(self, event: ToolResultEvent) -> None:
        call_id = event.tool_call_id or ""
        # Unknown when the app was restarted while the tool waited for the user.
        label = self._running.pop(call_id, "Last step")
        update = self._updates.pop(call_id, None)
        block = self._blocks.pop(call_id, update)
        if event.is_error and self._show_tool_calls:
            if block is None:
                self._show_activity("")
                block = self._ui.add_ephemeral_block("", label, "")
            else:
                block.upgrade(label, "")  # names the step, below its communication if any
            block.set_error()
        elif block is not None:
            block.set_done()

        self._show_current_activity()

    def handle_response(self, event: ResponseEvent) -> None:
        self._show_activity("")
        if self._agent_msg is None and event.content:
            self._agent_msg = self._ui.add_message("agent", event.content)

    async def handle_error(self, event: ErrorEvent) -> None:
        await self._fail(event.content)

    async def handle_exception(self, exc: Exception) -> None:
        await self._fail(f"Error: {exc}")

    async def _fail(self, message: str) -> None:
        self._show_activity("")
        await self._finish_agent_message()
        self._ui.add_message("error", f"✗ {message}")

    # ── Cleanup ───────────────────────────────────────────────────────────────

    async def cleanup(self) -> None:
        """Finalise all open UI elements (called from the run_agent finally block)."""
        self._show_activity("")
        for block in self._blocks.values():
            block.set_done()
        await self._finish_agent_message()
