"""Component tests: CLIController with a stub UIAdapter and stub service.

CLIController is a 442-line orchestrator that mediates between the Textual UI
(``UIAdapter``) and ``OpenDataSciTuiService``. These tests mock at the
lowest possible boundary — the adapter and the service — and drive the
controller through every public entry point:

* on_submit dispatch (text, slash commands, paste attachments, awaiting-choice)
* every slash command branch (/help, /clear, /compact, /export,
  /ls-workspace, /models, /stop, /vars, unknown)
* the choice-prompt state machine (letter answer, free-form, cancel)
* run_agent streaming dispatch into _TurnPresenter
* export to a file in tmp_path

The result: one test per pathway covers a long slice of controller code.
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from opendatasci._tui.adapter import (
    ActivityHandle,
    EphemeralHandle,
    MessageHandle,
    PendingMessageHandle,
    TurnStatusHandle,
    UIAdapter,
)
from opendatasci._tui.controller import CLIController
from opendatasci._tui.service import OpenDataSciTuiService
from opendatasci.streaming.events import (
    ApprovalRequiredEvent,
    ErrorEvent,
    InputRequiredEvent,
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

# ---------------------------------------------------------------------------
# Stub UIAdapter
# ---------------------------------------------------------------------------


class _RecordingMessageHandle(MessageHandle):
    def __init__(self, role: str, content: str = "") -> None:
        self.role = role
        self.contents: list[str] = [content] if content else []
        self.finished = False

    async def append(self, chunk: str) -> None:
        self.contents.append(chunk)

    async def set_content(self, text: str) -> None:
        self.contents = [text]

    async def finish(self) -> None:
        self.finished = True

    @property
    def text(self) -> str:
        return "".join(self.contents)


class _RecordingEphemeral(EphemeralHandle):
    def __init__(self) -> None:
        self.done = False
        self.error = False
        self.dismissed = False
        self.communication: str | None = None
        self.upgraded: tuple[str, str] | None = None
        self.task_done_indices: list[int] = []

    def dismiss(self) -> None:
        self.dismissed = True

    def set_done(self) -> None:
        self.done = True

    def set_error(self) -> None:
        self.error = True

    def is_running(self) -> bool:
        return not (self.done or self.error or self.dismissed)

    def mark_task_done(self, idx: int) -> None:
        self.task_done_indices.append(idx)

    def mark_task_error(self, idx: int) -> None:
        pass

    def update_task_activity(self, idx: int, activity: str) -> None:
        pass

    def set_communication(self, text: str | None) -> None:
        self.communication = text

    def upgrade(self, label: str, summary: str) -> None:
        self.upgraded = (label, summary)


class _RecordingActivity(ActivityHandle):
    def __init__(self, label: str) -> None:
        self.label = label
        self.dismissed = False
        self.finished: str | None = None

    def dismiss(self) -> None:
        self.dismissed = True

    def finish(self, summary: str) -> None:
        self.finished = summary


class _RecordingTurnStatus(TurnStatusHandle):
    def __init__(self) -> None:
        self.state = "running"
        self.last_context: int | None = None

    def wait_for_user(self) -> None:
        self.state = "waiting"

    def resume(self) -> None:
        self.state = "running"

    def stop(self) -> None:
        self.state = "stopped"

    def update_context(self, context_tokens: int | None) -> None:
        self.last_context = context_tokens


class _RecordingPendingMessage(PendingMessageHandle):
    def __init__(self, text: str) -> None:
        self.text = text
        self.removed = False

    def remove(self) -> None:
        self.removed = True


class _RecordingUI(UIAdapter):
    """In-memory UIAdapter that records every call for assertion."""

    def __init__(self) -> None:
        self.messages: list[_RecordingMessageHandle] = []
        self.dividers = 0
        self.workspace_panels: list[list[str]] = []
        self.placeholders: list[str] = []
        self.input_classes: list[str] = []
        self.removed_input_classes: list[str] = []
        self.attachment_labels: list[str] = []
        self.hide_attachment_calls = 0
        self.cleared = 0
        self.stop_agent_calls = 0
        self.notices: list[tuple[str, bool]] = []
        self.input_values: list[tuple[str, int | None]] = []
        self.pending_messages: list[_RecordingPendingMessage] = []
        self.approval_prompts: list[tuple[str, str, str]] = []
        self.ephemerals: list[_RecordingEphemeral] = []
        self.config_panels: list[tuple[object, dict, list[str], object]] = []
        self.theme_refreshes = 0
        self.activities: list[_RecordingActivity] = []
        self.turn_statuses: list[_RecordingTurnStatus] = []

    def add_message(self, role: str, content: str = "") -> MessageHandle:
        h = _RecordingMessageHandle(role, content)
        self.messages.append(h)
        return h

    def add_divider(self) -> None:
        self.dividers += 1

    def add_turn_status_bar(self) -> TurnStatusHandle:
        self.turn_statuses.append(_RecordingTurnStatus())
        return self.turn_statuses[-1]

    def add_pending_message(self, text: str) -> PendingMessageHandle:
        h = _RecordingPendingMessage(text)
        self.pending_messages.append(h)
        return h

    def add_ephemeral_block(self, communication: str, label: str, summary: str) -> EphemeralHandle:
        h = _RecordingEphemeral()
        self.ephemerals.append(h)
        return h

    def add_task_block(self, communication: str, task_summaries: list[str]) -> EphemeralHandle:
        h = _RecordingEphemeral()
        self.ephemerals.append(h)
        return h

    def add_activity(self, label: str) -> ActivityHandle:
        self.activities.append(_RecordingActivity(label))
        return self.activities[-1]

    def clear_messages(self) -> None:
        self.messages = []
        self.cleared += 1

    def set_workspace(self, name: str) -> None:
        pass

    def set_workspace_root(self, path: Path) -> None:
        pass

    def set_input_placeholder(self, text: str) -> None:
        self.placeholders.append(text)

    def add_input_class(self, cls: str) -> None:
        self.input_classes.append(cls)

    def remove_input_class(self, cls: str) -> None:
        self.removed_input_classes.append(cls)

    def set_input_value(self, value: str, cursor: int | None = None) -> None:
        self.input_values.append((value, cursor))

    def show_completion(self, matches: list[str], selected: int) -> None:
        pass

    def hide_completion(self) -> None:
        pass

    def show_workspace_panel(self, files: list[str]) -> None:
        self.workspace_panels.append(files)

    def show_approval_prompt(self, command: str, description: str, heads_up: str) -> None:
        self.approval_prompts.append((command, description, heads_up))

    def show_attachment(self, label: str) -> None:
        self.attachment_labels.append(label)

    def hide_attachment(self) -> None:
        self.hide_attachment_calls += 1

    def show_notice(self, text: str, *, warning: bool = False) -> None:
        self.notices.append((text, warning))

    def stop_agent(self) -> None:
        self.stop_agent_calls += 1

    def open_config_panel(
        self, root, initial_values, start_path, on_apply, initial_mcp_servers=None
    ) -> None:
        self.config_panels.append((root, dict(initial_values), list(start_path), on_apply))

    def refresh_theme(self) -> None:
        self.theme_refreshes += 1


# ---------------------------------------------------------------------------
# Service stub
# ---------------------------------------------------------------------------


def _make_service_stub(
    *,
    astream_events: list | None = None,
    workspace_files: list[str] | None = None,
    compact_summary: str | None = "summary text",
    compact_raises: Exception | None = None,
    reset_raises: Exception | None = None,
) -> MagicMock:
    svc = MagicMock(spec=OpenDataSciTuiService)
    svc.close = AsyncMock()
    svc.get_workspace_files = MagicMock(return_value=workspace_files or [])
    svc.clear_context = AsyncMock(side_effect=reset_raises)
    if compact_raises is not None:
        svc.compact_chat_history = AsyncMock(side_effect=compact_raises)
    else:
        svc.compact_chat_history = AsyncMock(return_value=compact_summary)

    # Mirrors the real agent: paused (is_user_input_required() == True) once a
    # choice/approval event is yielded, until a resume method clears it.
    state = {"input_required": False}

    async def _astream(_query):
        for ev in astream_events or []:
            state["input_required"] = isinstance(ev, (InputRequiredEvent, ApprovalRequiredEvent))
            yield ev

    async def _resume(_answer):
        state["input_required"] = False
        return
        yield  # make it a generator

    svc.astream = _astream
    svc.resume_with_input = _resume
    svc.resume_with_approval = _resume
    svc.is_user_input_required = AsyncMock(side_effect=lambda: state["input_required"])
    svc.task_manager = MagicMock()
    svc.task_manager.has_task_updates = AsyncMock(return_value=False)
    svc.cross_session_manager = None
    return svc


def _make_controller(
    tmp_path: Path | None = None,
    service: MagicMock | None = None,
) -> tuple[CLIController, _RecordingUI]:
    ui = _RecordingUI()
    from opendatasci.configs import OpenDataSciConfig

    ctrl = CLIController(
        ui=ui,
        workspace_path=str(tmp_path or Path.cwd()),
        datasci_config=OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5"),
        session_id="test-session",
    )
    if service is not None:
        ctrl._service = service
    return ctrl, ui


async def _compact(ctrl: CLIController, raw: str) -> None:
    """Submit *raw*, a ``/compact`` command, and do what the app then does."""
    action, instructions = await ctrl.on_submit(raw)
    assert action == "compact"
    await ctrl.compact(instructions)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOnSubmit:
    """on_submit routes input to the correct branch."""

    async def test_empty_input_is_noop(self):
        ctrl, _ = _make_controller(service=_make_service_stub())
        action, payload = await ctrl.on_submit("")
        assert action == ""
        assert payload == ""

    async def test_text_query_returns_run(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        action, payload = await ctrl.on_submit("What is the average?")
        assert action == "run"
        assert payload == "What is the average?"
        # The user bubble must have been added.
        assert any(m.role == "user" for m in ui.messages)

    async def test_busy_agent_queues_input_instead_of_running(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl._agent_running = True
        action, _ = await ctrl.on_submit("Another question")
        assert action == ""
        # No new chat message — the input is pinned instead.
        assert ui.messages == []
        assert len(ui.pending_messages) == 1
        assert ui.pending_messages[0].text == "Another question"
        assert len(ctrl._pending_queue) == 1

    async def test_slash_command_quit(self):
        ctrl, _ = _make_controller(service=_make_service_stub())
        action, _ = await ctrl.on_submit("/exit")
        assert action == "quit"

    async def test_unknown_slash_command_warns(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        action, _ = await ctrl.on_submit("/bogus")
        assert action == ""
        assert any("unknown command" in m.text.lower() for m in ui.messages)


class TestSlashCommands:
    """Each slash command should reach the right service method or UI element."""

    async def test_help_message_lists_commands(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        await ctrl.on_submit("/help")
        assert any("Available Commands" in m.text for m in ui.messages)

    async def test_config_opens_panel_at_root(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        await ctrl.on_submit("/config")
        assert len(ui.config_panels) == 1
        assert ui.config_panels[0][2] == []

    async def test_settings_opens_panel_at_root(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        await ctrl.on_submit("/settings")
        assert len(ui.config_panels) == 1
        assert ui.config_panels[0][2] == []

    async def test_models_opens_panel_at_models_node(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        await ctrl.on_submit("/models")
        assert len(ui.config_panels) == 1
        assert ui.config_panels[0][2] == ["models"]

    async def test_reset_is_no_longer_a_command(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)
        await ctrl.on_submit("/reset")
        svc.clear_context.assert_not_awaited()
        assert "Unknown command" in ui.messages[-1].text

    async def test_clear_handles_service_error_but_still_clears(self):
        svc = _make_service_stub(reset_raises=RuntimeError("kaboom"))
        ctrl, ui = _make_controller(service=svc)
        await ctrl.on_submit("/clear")  # should not raise
        assert ui.cleared == 1
        assert ui.messages == []

    async def test_clear_context_calls_service_and_leaves_the_chat_empty(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)
        await ctrl.on_submit("/clear")
        svc.clear_context.assert_awaited_once()
        assert ui.cleared == 1
        assert ui.messages == []

    async def test_compact_clears_and_shows_only_the_command(self):
        svc = _make_service_stub(compact_summary="condensed history")
        ctrl, ui = _make_controller(service=svc)
        await _compact(ctrl, "/compact")
        svc.compact_chat_history.assert_awaited_once()
        assert ui.cleared == 1
        assert [m.text for m in ui.messages] == ["/compact"]

    async def test_compact_failure_is_shown_and_clears_nothing(self):
        svc = _make_service_stub(compact_raises=RuntimeError("nope"))
        ctrl, ui = _make_controller(service=svc)
        await _compact(ctrl, "/compact")
        assert ui.cleared == 0
        assert [m.text for m in ui.messages] == ["✗ Couldn't compact: nope"]

    async def test_ls_workspace_calls_panel(self):
        svc = _make_service_stub(workspace_files=["a.csv", "b.csv"])
        ctrl, ui = _make_controller(service=svc)
        await ctrl.on_submit("/ls-workspace")
        assert ui.workspace_panels == [["a.csv", "b.csv"]]

    async def test_stop_agent_stops_the_ui(self):
        # Ctrl+C / Esc call CLIController.stop_agent() directly now (app.py),
        # not through a slash command.
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True
        await ctrl.stop_agent()
        assert ui.stop_agent_calls == 1

    async def test_vars_command_is_deprecated(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        await ctrl.on_submit("/vars")
        assert any("/vars" in m.text and "removed" in m.text for m in ui.messages)


class TestChoicePrompt:
    """The input_required state machine: prompt, letter answer, free text, cancel."""

    async def test_show_choice_prompt_sets_awaiting(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        await ctrl._show_choice_prompt("Pick one", ["red", "blue"])
        assert ctrl.awaiting_choice is True
        assert "awaiting-choice" in ui.input_classes

    async def test_letter_answer_returns_resume_input_action(self):
        svc = _make_service_stub()
        ctrl, _ = _make_controller(service=svc)
        await ctrl._show_choice_prompt("Pick one", ["red", "blue"])
        action, payload = await ctrl.on_submit("B")
        assert action == "resume_input"
        assert payload == "blue"
        assert ctrl.awaiting_choice is False

    async def test_other_choice_enters_custom_input_mode(self):
        svc = _make_service_stub()
        ctrl, _ = _make_controller(service=svc)
        await ctrl._show_choice_prompt("Pick one", ["red", "blue"])
        # Two options -> labels A, B; "Other" label is C.
        action, _ = await ctrl.on_submit("C")
        # Still in awaiting-choice mode — waiting for free-form answer.
        assert action == ""
        assert ctrl.awaiting_choice is True
        action, payload = await ctrl.on_submit("custom answer")
        assert action == "resume_input"
        assert payload == "custom answer"

    async def test_cancel_choice_returns_cancel_string(self):
        svc = _make_service_stub()
        ctrl, _ = _make_controller(service=svc)
        await ctrl._show_choice_prompt("Pick one", ["red", "blue"])
        result = await ctrl.cancel_choice()
        assert result == "cancel"
        assert ctrl.awaiting_choice is False


class TestRunAgent:
    """run_agent streams events through _TurnPresenter."""

    async def test_runs_streamed_events_to_completion(self):
        events = [
            TokenEvent(content="Hello "),
            TokenEvent(content="world."),
            ResponseEvent(content="Hello world."),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)
        await ctrl.run_agent("hi")
        # After completion, _agent_running flips back to False.
        assert ctrl._agent_running is False
        # The agent message bubble received the streamed tokens.
        agent_msgs = [m for m in ui.messages if m.role == "agent"]
        assert any("Hello" in m.text for m in agent_msgs)

    async def test_tool_call_and_result_routed_to_presenter(self):
        events = [
            ToolCallEvent(
                tool="list_workspace_files",
                tool_call_id="id1",
                summary="Listing",
            ),
            ToolResultEvent(content="ok", tool_call_id="id1", is_error=False),
            ResponseEvent(content="done"),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)
        await ctrl.run_agent("ls")
        # The presenter must have closed by handle_response — no exceptions raised.
        assert ctrl._agent_running is False

    async def test_failed_tool_call_resolves_ephemeral_as_error(self):
        """A tool_result with is_error=True must mark the running ephemeral block
        as errored (not leave it spinning). This is the TUI-visible symptom of
        the on_tool_error regression: the tool-call block spun forever because
        no ToolResultEvent was ever produced for a raising tool."""
        events = [
            ToolCallEvent(
                tool="list_workspace_files",
                tool_call_id="id1",
                summary="Listing",
            ),
            ToolResultEvent(content="Error: boom", tool_call_id="id1", is_error=True),
            ResponseEvent(content="done"),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)
        ctrl._show_tool_calls = True
        await ctrl.run_agent("ls")
        assert ctrl._agent_running is False
        assert len(ui.ephemerals) == 1
        assert ui.ephemerals[0].error is True
        assert ui.ephemerals[0].done is False
        assert not ui.ephemerals[0].is_running()

    @pytest.mark.parametrize("show_tool_calls", [True, False])
    async def test_what_went_wrong_in_a_tool_is_never_shown(self, show_tool_calls):
        events = [
            ToolCallEvent(tool="execute", tool_call_id="id1", summary="Training"),
            ToolResultEvent(content="Traceback: secret detail", tool_call_id="id1", is_error=True),
            ResponseEvent(content="done"),
        ]
        ctrl, ui = _make_controller(service=_make_service_stub(astream_events=events))
        ctrl._show_tool_calls = show_tool_calls
        await ctrl.run_agent("train")
        assert [block.error for block in ui.ephemerals] == ([True] if show_tool_calls else [])
        shown = [vars(item) for item in (*ui.ephemerals, *ui.messages)]
        assert "done" in str(shown)
        assert "secret detail" not in str(shown)

    async def test_input_required_event_opens_prompt(self):
        events = [
            InputRequiredEvent(content="What now?", choices=["A choice", "Another choice"]),
            ResponseEvent(content=""),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, _ = _make_controller(service=svc)
        await ctrl.run_agent("question")
        assert ctrl.awaiting_choice is True

    async def test_exception_during_stream_caught_by_presenter(self):
        async def _bad_astream(_query):
            raise RuntimeError("upstream went down")
            yield  # pragma: no cover — make it an async generator

        svc = _make_service_stub()
        svc.astream = _bad_astream
        ctrl, ui = _make_controller(service=svc)
        await ctrl.run_agent("Q")
        assert ctrl._agent_running is False
        # Presenter writes an error message into the agent bubble.
        assert any("Error" in m.text for m in ui.messages)


class TestStreamingAllEventTypes:
    """Single end-to-end run that exercises every _TurnPresenter handler.

    A wide-coverage test: it feeds reasoning, tokens, tool_communication,
    tool_call, tool_result, task_done, subagent_event, usage, and error
    events in one stream so every dispatch branch in run_agent + presenter
    fires together.
    """

    async def test_dispatches_every_event_type(self):
        events = [
            ReasoningEvent(content="thinking..."),
            ToolCommunicationEvent(
                content="working on it",
                tool_call_id="tc1",
                tool_name="list_workspace_files",
            ),
            ToolCallEvent(
                tool="list_workspace_files",
                tool_call_id="tc1",
                summary="Listing",
            ),
            ToolResultEvent(content="files: a.csv", tool_call_id="tc1", is_error=False),
            ToolCallEvent(
                tool="task",
                tool_call_id="tc2",
                task_summaries=["w1", "w2"],
            ),
            SubagentEvent(
                content="execute",
                task_idx=0,
                event_type="task_tool_call",
                summary="compute mean",
            ),
            SubagentEvent(content="", task_idx=0, event_type="task_tool_result"),
            TaskDoneEvent(task_idx=0, success=True),
            TaskDoneEvent(task_idx=1, success=False),
            ToolResultEvent(content="ok", tool_call_id="tc2", is_error=False),
            UsageEvent(
                input_tokens=100,
                output_tokens=200,
                cache_read_tokens=10,
                cache_creation_tokens=5,
            ),
            TokenEvent(content="Final "),
            TokenEvent(content="answer."),
            ResponseEvent(content="Final answer."),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)
        await ctrl.run_agent("Q")
        assert ctrl._agent_running is False

    async def test_hidden_tool_call_skips_block(self):
        """Tools with show_tool_call=False emit tool_result without a paired ephemeral; no crash."""
        events = [
            ToolCallEvent(
                tool="ask_user_mcq",
                tool_call_id="hidden1",
                summary="",
            ),
            ToolResultEvent(content="recorded", tool_call_id="hidden1", is_error=False),
            ResponseEvent(content="done"),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, _ = _make_controller(service=svc)
        await ctrl.run_agent("Q")
        assert ctrl._agent_running is False

    async def test_error_event_renders_to_agent_bubble(self):
        events = [
            ErrorEvent(content="Authentication failed"),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)
        await ctrl.run_agent("Q")
        assert any("Authentication failed" in m.text for m in ui.messages)


class TestPasteAttachment:
    """Paste-attachment lifecycle: on_paste shows pill, clear_paste hides it."""

    def test_paste_then_clear_cycle(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl.on_paste("multi\nline\ntext")
        assert ui.attachment_labels  # at least one pill label registered
        ctrl.clear_paste_attachment()
        assert ui.hide_attachment_calls >= 1


class TestCloseLifecycle:
    """close() closes the agent if any; is a no-op when no agent is loaded."""

    async def test_close_closes_the_agent_when_loaded_and_is_safe_otherwise(self):
        ctrl, _ = _make_controller(service=_make_service_stub())
        close_agent = AsyncMock()
        ctrl._exit_stack.push_async_callback(close_agent)
        await ctrl.close()
        close_agent.assert_awaited_once()

        # No service -> still safe to call.
        ctrl_no_svc, _ = _make_controller(service=None)
        await ctrl_no_svc.close()


class TestServiceNotReadyHandling:
    """Service raising RuntimeError on commands is surfaced as a UI message."""

    async def test_ls_workspace_handles_error(self):
        svc = _make_service_stub()
        svc.get_workspace_files = MagicMock(side_effect=RuntimeError("not ready"))
        ctrl, ui = _make_controller(service=svc)
        await ctrl.on_submit("/ls-workspace")
        assert any("not ready" in m.text for m in ui.messages)


class TestPendingMessageQueueDrain:
    """Messages queued while the agent is busy are drained automatically after the turn ends."""

    async def test_queued_message_processed_after_turn_completes(self):
        events = [ResponseEvent(content="ok")]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)

        # Manually queue a message as if the user submitted while agent was busy.
        msg = ctrl._pending_queue.enqueue("queued query", "queued display")
        handle = MagicMock()
        ctrl._pending_handles[msg.id] = handle

        await ctrl.run_agent("first query")

        # The dequeue path adds a user message for the queued display.
        user_msgs = [m for m in ui.messages if m.role == "user"]
        assert any("queued display" in m.text for m in user_msgs)
        # The pending handle must be removed once the message is picked up.
        handle.remove.assert_called_once()

    async def test_queue_empty_after_drain(self):
        events = [ResponseEvent(content="done")]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)

        ctrl._pending_queue.enqueue("q", "d")
        await ctrl.run_agent("first query")

        assert ctrl._pending_queue.is_empty()

    async def test_queued_messages_run_in_submission_order(self):
        events = [ResponseEvent(content="done")]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)

        for label in ["first", "second", "third"]:
            ctrl._pending_queue.enqueue(f"{label} query", f"{label} display")

        await ctrl.run_agent("initial query")

        user_msgs = [m for m in ui.messages if m.role == "user"]
        displays = [m.text for m in user_msgs]
        # User messages for queued items appear in enqueue order.
        first_idx = next(i for i, d in enumerate(displays) if "first display" in d)
        second_idx = next(i for i, d in enumerate(displays) if "second display" in d)
        third_idx = next(i for i, d in enumerate(displays) if "third display" in d)
        assert first_idx < second_idx < third_idx

    async def test_the_agent_takes_the_queued_messages_as_it_works(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl._agent_running = True
        await ctrl.on_submit("use recall")
        await ctrl.on_submit("/when-done write the report")

        [message] = await ctrl._pull_queued_messages()

        assert message.content[0]["text"] == "use recall"
        assert [(m.role, m.text) for m in ui.messages] == [("user", "use recall")]
        assert [pill.removed for pill in ui.pending_messages] == [True, False]
        assert await ctrl._pull_queued_messages() == []

    async def test_drain_stops_when_choice_prompt_active(self):
        events = [
            InputRequiredEvent(content="Choose:", choices=["Yes", "No"]),
            ResponseEvent(content=""),
        ]
        svc = _make_service_stub(astream_events=events)
        ctrl, ui = _make_controller(service=svc)

        ctrl._pending_queue.enqueue("follow-up", "follow-up display")
        await ctrl.run_agent("initial query")

        # The queue still has the pending message because we're waiting for a choice.
        assert not ctrl._pending_queue.is_empty()
        assert ctrl.awaiting_choice is True


def _record_turns(svc: MagicMock, events: list) -> list[list[str]]:
    """Make *svc* answer every turn with *events*; return each turn's message texts."""
    turns: list[list[str]] = []

    async def _astream(query):
        invocations = query if isinstance(query, list) else [query]
        turns.append(
            [
                "".join(block["text"] for block in invocation.content if block["type"] == "text")
                for invocation in invocations
            ]
        )
        for ev in events:
            yield ev

    svc.astream = _astream
    return turns


class TestWhenDone:
    """/when-done messages go to the agent only once it has given its final answer."""

    async def test_queued_while_the_agent_works(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl._agent_running = True

        action, _ = await ctrl.on_submit("/when-done run the tests")

        assert action == ""
        assert [m.text for m in ui.pending_messages] == ["/when-done run the tests"]

    async def test_runs_now_when_the_agent_is_idle(self):
        ctrl, ui = _make_controller(service=_make_service_stub())

        action, query = await ctrl.on_submit("/when-done run the tests")

        assert (action, query) == ("run", "run the tests")
        assert ctrl._pending_queue.is_empty()

    async def test_without_text_says_what_it_takes(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl._agent_running = True

        action, _ = await ctrl.on_submit("/when-done   ")

        assert action == ""
        assert ctrl._pending_queue.is_empty()
        assert "/when-done" in ui.messages[-1].text

    async def test_sent_after_the_final_answer_and_after_other_queued_messages(self):
        svc = _make_service_stub()
        turns = _record_turns(svc, [ResponseEvent(content="done")])
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True
        await ctrl.on_submit("/when-done run the tests")
        await ctrl.on_submit("also check the nulls")
        ctrl._agent_running = False

        await ctrl.run_agent("clean the data")

        assert turns == [["clean the data"], ["also check the nulls"], ["run the tests"]]
        assert ctrl._pending_queue.is_empty()
        assert all(pill.removed for pill in ui.pending_messages)

    async def test_each_is_sent_once_the_agent_is_done_with_the_previous(self):
        svc = _make_service_stub()
        turns = _record_turns(svc, [ResponseEvent(content="done")])
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True
        await ctrl.on_submit("/when-done first")
        await ctrl.on_submit("/when-done second")
        ctrl._agent_running = False

        await ctrl.run_agent("start")

        assert turns == [["start"], ["first"], ["second"]]

    async def test_kept_when_the_turn_ends_without_a_final_answer(self):
        svc = _make_service_stub()
        turns = _record_turns(svc, [ErrorEvent(content="boom")])
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True
        await ctrl.on_submit("/when-done run the tests")
        ctrl._agent_running = False

        await ctrl.run_agent("clean the data")

        assert turns == [["clean the data"]]
        assert not ctrl._pending_queue.is_empty()

    async def test_kept_while_the_agent_asks_the_user(self):
        svc = _make_service_stub(
            astream_events=[InputRequiredEvent(content="Which?", choices=["A", "B"])]
        )
        ctrl, ui = _make_controller(service=svc)
        await ctrl.run_agent("clean the data")
        assert ctrl.awaiting_choice

        action, _ = await ctrl.on_submit("/when-done run the tests")

        assert action == ""
        assert ctrl.awaiting_choice  # not taken as the answer
        assert [m.text for m in ui.pending_messages] == ["/when-done run the tests"]


class TestCompactInstructions:
    async def test_compact_passes_the_users_instructions(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)

        await _compact(ctrl, "/compact keep the AUC and the feature list")

        svc.compact_chat_history.assert_awaited_once_with(
            instructions="keep the AUC and the feature list"
        )
        assert ui.messages[-1].text == "/compact keep the AUC and the feature list"

    async def test_compact_without_instructions(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)

        await _compact(ctrl, "/compact")

        svc.compact_chat_history.assert_awaited_once_with(instructions=None)


class TestCancelPendingMessages:
    """/cancel-all-messages and /cancel-message manage the pending queue."""

    async def test_cancel_all_messages_clears_queue(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True

        await ctrl.on_submit("pending 1")
        await ctrl.on_submit("pending 2")
        ctrl._agent_running = False

        await ctrl.on_submit("/cancel-all-messages")

        assert ctrl._pending_queue.is_empty()

    async def test_cancel_all_messages_shows_no_output(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True
        await ctrl.on_submit("pending 1")
        await ctrl.on_submit("pending 2")
        ctrl._agent_running = False

        await ctrl.on_submit("/cancel-all-messages")

        assert ui.messages == []

    async def test_cancel_all_messages_on_empty_queue_shows_no_output(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)

        await ctrl.on_submit("/cancel-all-messages")

        assert ui.messages == []

    async def test_cancel_all_messages_removes_pending_handles(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True
        await ctrl.on_submit("pending msg")
        ctrl._agent_running = False

        # Confirm the pending message pill was shown in the UI.
        assert len(ui.pending_messages) == 1
        await ctrl.on_submit("/cancel-all-messages")
        # The pending message handle must have been removed from the UI.
        assert ui.pending_messages[0].removed

    async def test_cancel_last_message_removes_only_most_recent(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)
        ctrl._agent_running = True
        await ctrl.on_submit("first pending")
        await ctrl.on_submit("second pending")
        ctrl._agent_running = False

        await ctrl.on_submit("/cancel-message")

        # One message remains in the queue, and no output was shown.
        assert len(ctrl._pending_queue) == 1
        assert ui.messages == []

    async def test_cancel_last_message_on_empty_queue_shows_no_output(self):
        svc = _make_service_stub()
        ctrl, ui = _make_controller(service=svc)

        await ctrl.on_submit("/cancel-message")

        assert ui.messages == []


class TestOnInputChanged:
    """on_input_changed routes through CompletionState and updates the UI."""

    def test_slash_prefix_shows_completion_popup(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        # "/c" matches /clear, /compact, /cancel-*, etc.
        result = ctrl.on_input_changed("/c")
        assert result is False
        assert ctrl.has_completion_matches

    def test_completing_flag_returns_true_without_showing_popup(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl.suppress_next_input_change()  # simulate: completion handler set the flag
        result = ctrl.on_input_changed("/clear")
        assert result is True
        # Flag was cleared after being consumed
        assert not ctrl.is_suppressing_input_change

    def test_plain_text_does_not_show_completion(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl.on_input_changed("describe the data")
        assert not ctrl.has_completion_matches

    def test_hide_completion_called_after_text_clears_slash(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl.on_input_changed("/c")  # show popup
        ctrl.on_input_changed("normal text")  # switch away → should hide
        assert not ctrl.has_completion_matches

    def test_cycle_completion_advances_selection(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl.on_input_changed("/c")
        result = ctrl.cycle_completion("/c", direction=1)
        assert result is True  # a completion was applied

    def test_hide_completion_clears_matches(self):
        ctrl, ui = _make_controller(service=_make_service_stub())
        ctrl.on_input_changed("/c")
        ctrl.hide_completion()
        assert not ctrl.has_completion_matches


class TestSlashCommandArguments:
    """Slash commands tolerate trailing text — only the head token is matched (2.1.3)."""

    async def test_help_with_trailing_text_still_runs_help(self):
        ctrl, ui = _make_controller()
        action, _ = await ctrl.on_submit("/help me please")
        assert action == ""
        assert "Unknown command" not in ui.messages[-1].text

    async def test_exit_with_trailing_text_quits(self):
        ctrl, _ = _make_controller()
        action, _ = await ctrl.on_submit("/exit now")
        assert action == "quit"

    async def test_unknown_command_with_args_still_warns(self):
        ctrl, ui = _make_controller()
        await ctrl.on_submit("/bogus something")
        assert "Unknown command" in ui.messages[-1].text


class TestWhileStarting:
    """The user can write from the start; messages go out once the agent is ready."""

    @staticmethod
    def _open_session(ctrl, outcome):
        """Make the session open once ``ready`` is set, with *outcome*."""
        ready = asyncio.Event()

        async def open_session(*_):
            await ready.wait()
            if isinstance(outcome, Exception):
                raise outcome
            ctrl._service = outcome

        ctrl._open_session = open_session
        return ready

    async def test_messages_wait_for_the_agent_and_then_go_out(self):
        service = _make_service_stub(astream_events=[ResponseEvent(content="Hello!")])
        ctrl, ui = _make_controller()
        ready = self._open_session(ctrl, service)
        boot = asyncio.create_task(ctrl.boot())
        await asyncio.sleep(0)

        assert await ctrl.on_submit("hi") == ("", "")
        assert [a.label for a in ui.activities] == ["Getting ready"]
        assert not ui.activities[0].dismissed
        assert [m.text for m in ui.messages] == []

        ready.set()
        await boot
        assert ui.activities[0].dismissed
        assert ui.pending_messages[0].removed
        assert [(m.role, m.text) for m in ui.messages] == [("user", "hi"), ("agent", "Hello!")]

    async def test_a_failed_start_is_explained(self):
        ctrl, ui = _make_controller()
        ready = self._open_session(ctrl, ValueError("no key"))
        boot = asyncio.create_task(ctrl.boot())
        await asyncio.sleep(0)
        await ctrl.on_submit("hi")
        ready.set()
        await boot

        assert ui.activities[0].dismissed
        assert ui.pending_messages[0].removed
        assert "no key" in ui.messages[-1].text

        assert await ctrl.on_submit("hi again") == ("", "")
        assert "Startup failed" in ui.messages[-1].text


class TestWhileAnApprovalIsPending:
    async def _pause(self):
        service = _make_service_stub(
            astream_events=[
                ToolCallEvent(tool="execute", tool_call_id="1", summary="Deleting x"),
                ApprovalRequiredEvent(command="rm x", description="Deletes x.\n\nFor good."),
            ]
        )
        ctrl, ui = _make_controller(service=service)
        await ctrl.run_agent("clean up")
        return ctrl, ui

    async def test_the_command_is_shown_and_the_status_says_who_is_awaited(self):
        _, ui = await self._pause()
        assert ui.approval_prompts == [("rm x", "Deletes x.\n\nFor good.", "")]
        assert [status.state for status in ui.turn_statuses] == ["waiting"]

    async def test_a_message_is_queued_and_sent_after_the_answer(self):
        ctrl, ui = await self._pause()
        assert await ctrl.on_submit("then plot it") == ("", "")
        assert not ui.pending_messages[0].removed
        assert ctrl.awaiting_approval

        await ctrl.resume_with_approval(True)
        assert ui.pending_messages[0].removed
        assert ui.messages[-1].text == "then plot it"

    @pytest.mark.parametrize(("approved", "activity"), [(True, "Deleting x"), (False, "Thinking")])
    async def test_the_answer_resumes_the_same_turn(self, approved, activity):
        ctrl, ui = await self._pause()
        await ctrl.resume_with_approval(approved)
        assert ui.activities[-1].label == activity
        assert [status.state for status in ui.turn_statuses] == ["stopped"]


class TestWhileAQuestionIsPending:
    async def _ask(self, draft: str = ""):
        """Have the agent ask a question while the user has typed *draft*."""
        service = _make_service_stub(
            astream_events=[InputRequiredEvent(content="Which?", choices=["Red", "Blue"])]
        )
        ctrl, ui = _make_controller(service=service)
        ctrl.on_input_changed(draft)
        await ctrl.run_agent("plot it")
        return ctrl, ui

    async def test_a_message_being_typed_is_queued_and_the_next_one_answers(self):
        ctrl, ui = await self._ask(draft="also add")
        assert await ctrl.on_submit("also add a title") == ("", "")
        assert [m.text for m in ui.pending_messages] == ["also add a title"]
        assert ctrl.awaiting_choice
        assert await ctrl.on_submit("B") == ("resume_input", "Blue")

    async def test_replacing_the_draft_answers(self):
        ctrl, ui = await self._ask(draft="also add")
        assert await ctrl.on_submit("A") == ("resume_input", "Red")
        assert ui.pending_messages == []

    async def test_the_question_does_not_mention_esc_once_answered(self):
        _, ui = await self._ask()
        assert "Esc" not in ui.messages[-1].text
        assert "Esc to cancel" in ui.placeholders[-1]


async def test_queued_messages_go_out_once_the_agent_is_stopped():
    service = _make_service_stub()
    sent = []
    started = asyncio.Event()

    async def astream(query):
        sent.append(query)
        if len(sent) == 1:
            started.set()
            await asyncio.Event().wait()
        yield ResponseEvent(content="ok")

    service.astream = astream
    ctrl, ui = _make_controller(service=service)
    turn = asyncio.create_task(ctrl.run_agent("plot it"))
    await started.wait()
    await ctrl.on_submit("use only 2026 data")
    await ctrl.stop_agent()
    await ctrl.send_queued()
    assert turn.cancelled()
    assert "use only 2026 data" in str(sent[1][0].content)
    assert ui.pending_messages[0].removed
