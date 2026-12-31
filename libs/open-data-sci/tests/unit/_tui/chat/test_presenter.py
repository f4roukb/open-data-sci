"""Unit tests for _TurnPresenter (opendatasci._tui.chat.presenter)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from opendatasci._tui.chat.presenter import _TurnPresenter, apply_usage_event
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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ui() -> MagicMock:
    ui = MagicMock()
    msg = MagicMock()
    msg.append = AsyncMock()
    msg.set_content = AsyncMock()
    msg.finish = AsyncMock()
    ui.add_message.return_value = msg
    return ui


def _reasoning(content: str = "let me think") -> ReasoningEvent:
    return ReasoningEvent(content=content)


class _Item:
    """Something on the fake screen: "text…" while live, with what failed after it."""

    def __init__(self, items: list["_Item"], text: str, label: str = "", *, live: bool) -> None:
        self.items, self.text, self.label, self.live = items, text, label, live
        self.failed = False
        items.append(self)

    def __str__(self) -> str:
        shown = f"{self.text}…" if self.live else self.text
        return f"{shown} / ✗ {self.label}" if self.failed else shown

    def dismiss(self) -> None:
        self.items.remove(self)

    def set_done(self) -> None:
        self.live = False

    def set_error(self) -> None:
        self.live, self.failed = False, True

    def set_communication(self, text: str) -> None:
        self.text = text

    def upgrade(self, label: str, summary: str) -> None:
        self.label = summary or label


class _Activity(_Item):
    def finish(self, summary: str) -> None:
        self.text, self.live = summary, False


class _Message(_Item):
    async def append(self, chunk: str) -> None:
        self.text += chunk

    async def finish(self) -> None: ...


class _Screen:
    """The part of ``UIAdapter`` a turn uses, remembering what is on screen."""

    def __init__(self) -> None:
        self._items: list[_Item] = []

    @property
    def lines(self) -> list[str]:
        return [str(item) for item in self._items]

    def add_activity(self, label: str) -> _Item:
        return _Activity(self._items, label, live=True)

    def add_ephemeral_block(self, communication: str, label: str, summary: str) -> _Item:
        named = summary or label
        return _Item(self._items, communication or named, named, live=True)

    def add_task_block(self, communication: str, task_summaries: list[str]) -> _Item:
        return _Item(self._items, " + ".join([communication, *task_summaries]), live=True)

    def add_message(self, role: str, content: str = "") -> _Item:
        return _Message(self._items, content, live=False)


# ---------------------------------------------------------------------------
# handle_usage
# ---------------------------------------------------------------------------


class TestApplyUsageEvent:
    def _usage(self, **kwargs: object) -> UsageEvent:
        return UsageEvent(**kwargs)  # type: ignore[arg-type]

    def test_context_tokens_is_input_plus_output(self) -> None:
        bar = MagicMock()
        apply_usage_event(self._usage(input_tokens=1200, output_tokens=300), bar)
        bar.update_context.assert_called_once_with(1500)

    def test_missing_token_keys_yields_none_context(self) -> None:
        bar = MagicMock()
        apply_usage_event(self._usage(), bar)
        bar.update_context.assert_called_once_with(None)

    def test_none_turn_status_does_not_raise(self) -> None:
        apply_usage_event(self._usage(input_tokens=100, output_tokens=50), None)


# ---------------------------------------------------------------------------
# show_tool_call=False — tool calls must be invisible to the user
# ---------------------------------------------------------------------------


def _hidden_tool_call(tool_call_id: str = "h1") -> ToolCallEvent:
    # ask_user_mcq is registered with show_tool_call=False in _tui/tools_display.py
    return ToolCallEvent(
        tool="ask_user_mcq",
        tool_call_id=tool_call_id,
        summary="",
    )


def _visible_tool_call(tool_call_id: str = "v1") -> ToolCallEvent:
    return ToolCallEvent(
        tool="execute",
        tool_call_id=tool_call_id,
        summary="Training model",
    )


# ---------------------------------------------------------------------------
# communication suppressed when narration precedes the tool call
# ---------------------------------------------------------------------------


def _tool_comm(
    tool_call_id: str = "tc1", content: str = "Fetching results…"
) -> ToolCommunicationEvent:
    return ToolCommunicationEvent(
        content=content,
        tool_call_id=tool_call_id,
        tool_name="execute",
    )


def _token(content: str = "Let me run that.") -> TokenEvent:
    return TokenEvent(content=content)


# ---------------------------------------------------------------------------
# handle_tool_result — success vs error dispatch
# ---------------------------------------------------------------------------


def _tool_result(tool_call_id: str, *, is_error: bool = False) -> ToolResultEvent:
    return ToolResultEvent(content="output", tool_call_id=tool_call_id, is_error=is_error)


# ---------------------------------------------------------------------------
# task — worker block lifecycle
# ---------------------------------------------------------------------------


def _task_call(
    tool_call_id: str = "sw1",
    task_summaries: list[str] | None = None,
) -> ToolCallEvent:
    return ToolCallEvent(
        tool="task",
        tool_call_id=tool_call_id,
        task_summaries=task_summaries if task_summaries is not None else ["Task A", "Task B"],
    )


def _task_done(task_idx: int, success: bool = True) -> TaskDoneEvent:
    return TaskDoneEvent(task_idx=task_idx, success=success)


def _subagent_event(
    task_idx: int,
    tool_name: str = "execute",
    summary: str = "Running",
) -> SubagentEvent:
    return SubagentEvent(
        content=tool_name,
        task_idx=task_idx,
        event_type="task_tool_call",
        summary=summary,
    )


class TestSpawnWorkers:
    def _setup(self) -> tuple[_TurnPresenter, MagicMock, MagicMock]:
        ui = _make_ui()
        task_block = MagicMock()
        ui.add_task_block.return_value = task_block
        eph = MagicMock()
        eph.is_running.return_value = True
        ui.add_ephemeral_block.return_value = eph
        return _TurnPresenter(ui, show_tool_calls=True), ui, task_block

    async def test_task_creates_task_block_with_summaries(self) -> None:
        p, ui, _ = self._setup()
        await p.handle_tool_call(_task_call("sw1", ["Task A", "Task B"]))
        ui.add_task_block.assert_called_once_with("", ["Task A", "Task B"])

    async def test_task_done_success_marks_task_done(self) -> None:
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        p.handle_task_done(_task_done(0, success=True))
        wb.mark_task_done.assert_called_once_with(0)

    async def test_task_done_failure_marks_task_error(self) -> None:
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        p.handle_task_done(_task_done(1, success=False))
        wb.mark_task_error.assert_called_once_with(1)

    async def test_subagent_event_updates_task_activity(self) -> None:
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        p.handle_subagent_event(_subagent_event(0, "execute", "Training model"))
        wb.update_task_activity.assert_called_once()
        idx, activity = wb.update_task_activity.call_args.args
        assert idx == 0
        assert "Training model" in activity

    async def test_task_block_survives_subsequent_tool_call(self) -> None:
        """Regression: a non-task tool call after task must not clobber _task_block."""
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        # A second tool call fires while workers are still running
        await p.handle_tool_call(_visible_tool_call("v1"))
        p.handle_task_done(_task_done(0, success=True))
        wb.mark_task_done.assert_called_once_with(0)

    async def test_subagent_event_reaches_block_after_subsequent_tool_call(self) -> None:
        """Regression: activity updates must not be dropped after a concurrent tool call."""
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        await p.handle_tool_call(_visible_tool_call("v1"))
        p.handle_subagent_event(_subagent_event(1, "execute", "Fitting"))
        wb.update_task_activity.assert_called_once()

    async def test_tool_result_for_task_marks_block_done(self) -> None:
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        p.handle_tool_result(ToolResultEvent(tool_call_id="sw1"))
        wb.set_done.assert_called_once()

    async def test_tool_result_error_for_task_marks_block_error(self) -> None:
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        p.handle_tool_result(ToolResultEvent(tool_call_id="sw1", is_error=True))
        wb.set_error.assert_called_once()
        wb.set_done.assert_not_called()

    def test_task_done_is_no_op_before_task(self) -> None:
        p, _, wb = self._setup()
        p.handle_task_done(_task_done(0))
        wb.mark_task_done.assert_not_called()

    def test_subagent_event_is_no_op_before_task(self) -> None:
        p, _, wb = self._setup()
        p.handle_subagent_event(_subagent_event(0))
        wb.update_task_activity.assert_not_called()

    async def test_task_tool_result_clears_activity(self) -> None:
        """Regression: a finished tool call inside a worker must clear the inline
        activity so the row reverts to the subtask summary while the LLM is
        deciding the next step — otherwise the row would keep displaying the
        previous tool's name long after it finished."""
        p, _, wb = self._setup()
        await p.handle_tool_call(_task_call("sw1"))
        result_event = SubagentEvent(
            content="execute",
            task_idx=0,
            event_type="task_tool_result",
            success=True,
        )
        p.handle_subagent_event(result_event)
        wb.update_task_activity.assert_called_once_with(0, "")


# ---------------------------------------------------------------------------
# handle_subagent_event — activity fallbacks
# ---------------------------------------------------------------------------


class TestSubagentEventActivityFallbacks:
    async def _setup(self) -> tuple[_TurnPresenter, MagicMock]:
        ui = _make_ui()
        task_block = MagicMock()
        ui.add_task_block.return_value = task_block
        ui.add_ephemeral_block.return_value = MagicMock(is_running=MagicMock(return_value=True))
        p = _TurnPresenter(ui, show_tool_calls=True)
        await p.handle_tool_call(_task_call("sw1"))
        return p, task_block

    async def test_activity_falls_back_to_registry_label_when_no_summary(self) -> None:
        """When the subagent event carries no summary but the tool has a
        ToolDisplay in REGISTRY, the row activity must surface the registry
        label instead of the raw tool name."""
        from opendatasci._tui.chat.tools_display import ToolDisplay, _registry, register

        original = _registry.get("fake_demo_tool")
        register("fake_demo_tool", ToolDisplay(label="Demo Tool"))
        try:
            p, wb = await self._setup()
            p.handle_subagent_event(
                SubagentEvent(
                    content="fake_demo_tool",
                    task_idx=0,
                    event_type="task_tool_call",
                    summary="",
                )
            )
            _, activity = wb.update_task_activity.call_args.args
            assert activity == "Demo Tool"
        finally:
            if original is not None:
                _registry["fake_demo_tool"] = original
            else:
                _registry.pop("fake_demo_tool", None)

    async def test_activity_falls_back_to_raw_tool_name_when_no_display_and_no_summary(
        self,
    ) -> None:
        """Last-ditch fallback: unknown tool + no summary → render the bare tool name."""
        # "unregistered_xyz" is never registered; no setup needed.
        p, wb = await self._setup()
        p.handle_subagent_event(
            SubagentEvent(
                content="unregistered_xyz",
                task_idx=0,
                event_type="task_tool_call",
                summary="",
            )
        )
        _, activity = wb.update_task_activity.call_args.args
        assert activity == "unregistered_xyz"


# ---------------------------------------------------------------------------
# _make_label — unregistered tools use Title Case (Fix 1)
# ---------------------------------------------------------------------------


class TestMakeLabel:
    def test_unregistered_tool_title_cases_snake_name(self) -> None:
        event = ToolCallEvent(tool="fetch_weather_data", tool_call_id="tc1", summary="")
        label = _TurnPresenter._make_label(None, event)
        assert label == "Fetch Weather Data"

    def test_unregistered_tool_no_underscores_in_label(self) -> None:
        event = ToolCallEvent(tool="my_mcp_tool_name", tool_call_id="tc1", summary="")
        label = _TurnPresenter._make_label(None, event)
        assert "_" not in label
        assert label == "My Mcp Tool Name"

    def test_registered_tool_uses_display_label(self) -> None:
        from opendatasci._tui.chat.tools_display import ToolDisplay

        td = ToolDisplay(label="Run Code")
        event = ToolCallEvent(tool="execute", tool_call_id="tc1", summary="")
        label = _TurnPresenter._make_label(td, event)
        assert label == "Run Code"


# ---------------------------------------------------------------------------
# What the user sees as a turn goes
# ---------------------------------------------------------------------------


def _comm(call_id: str, content: str) -> ToolCommunicationEvent:
    return ToolCommunicationEvent(content=content, tool_call_id=call_id, tool_name="execute")


def _call(call_id: str, summary: str = "Training model") -> ToolCallEvent:
    return ToolCallEvent(tool="execute", tool_call_id=call_id, summary=summary)


def _result(call_id: str, *, is_error: bool = False) -> ToolResultEvent:
    return ToolResultEvent(tool_call_id=call_id, is_error=is_error)


class TestToolCallsHidden:
    """The default: updates stay on screen, tool calls and their failures don't."""

    async def test_the_agent_thinks_from_the_start(self) -> None:
        screen = _Screen()
        _TurnPresenter(screen)
        assert screen.lines == ["Thinking…"]

    async def test_a_tool_without_an_update_is_named_while_it_runs(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        await presenter.handle_tool_call(_call("1"))
        assert screen.lines == ["Training model…"]

        presenter.handle_tool_result(_result("1"))
        assert screen.lines == ["Thinking…"]

    async def test_a_tool_without_a_summary_is_named_by_its_label(self) -> None:
        screen = _Screen()
        await _TurnPresenter(screen).handle_tool_call(_call("1", summary=""))
        assert screen.lines == ["Command…"]

    async def test_a_tool_started_after_the_agents_text_is_named_too(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        await presenter.handle_token(TokenEvent(content="Now training."))
        assert screen.lines == ["Now training.", "Writing…"]

        # Its update would repeat what the text says.
        presenter.handle_tool_communication(_comm("1", "I'm training."))
        await presenter.handle_tool_call(_call("1"))
        assert screen.lines == ["Now training.", "Training model…"]

        presenter.handle_tool_result(_result("1"))
        assert screen.lines == ["Now training.", "Thinking…"]

    async def test_an_update_is_text_and_the_running_tool_is_named_below(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        presenter.handle_tool_communication(_comm("1", "Checking"))
        presenter.handle_tool_communication(_comm("1", "Checking for gaps"))
        assert screen.lines == ["Checking for gaps", "Thinking…"]
        await presenter.handle_tool_call(_call("1"))
        assert screen.lines == ["Checking for gaps", "Training model…"]

        presenter.handle_tool_result(_result("1"))
        assert screen.lines == ["Checking for gaps", "Thinking…"]

    async def test_a_failure_is_not_shown(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        await presenter.handle_tool_call(_call("1"))
        presenter.handle_tool_result(_result("1", is_error=True))
        assert screen.lines == ["Thinking…"]

    async def test_the_update_of_a_failed_tool_stays(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        presenter.handle_tool_communication(_comm("1", "Trying again"))
        await presenter.handle_tool_call(_call("1"))
        presenter.handle_tool_result(_result("1", is_error=True))
        assert screen.lines == ["Trying again", "Thinking…"]

    async def test_it_thinks_only_once_every_parallel_tool_is_done(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        presenter.handle_tool_communication(_comm("1", "Reading all"))
        await presenter.handle_tool_call(_call("1", "Reading A"))
        await presenter.handle_tool_call(_call("2", "Reading B"))
        await presenter.handle_tool_call(_call("3", "Reading C"))
        assert screen.lines == ["Reading all", "Reading A…"]

        presenter.handle_tool_result(_result("2"))
        assert screen.lines == ["Reading all", "Reading A…"]
        presenter.handle_tool_result(_result("3"))
        assert screen.lines == ["Reading all", "Reading A…"]
        presenter.handle_tool_result(_result("1"))
        assert screen.lines == ["Reading all", "Thinking…"]

    async def test_reasoning_leaves_how_long_it_took(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        presenter.handle_reasoning(_reasoning())
        presenter.handle_reasoning(_reasoning())
        assert screen.lines == ["Thinking…"]
        await presenter.handle_token(TokenEvent(content="Hi"))
        assert screen.lines == ["Thought for 0s", "Hi", "Writing…"]

    async def test_reasoning_keeps_the_activity_the_turn_started_with(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen, activity="Reading a message")
        presenter.handle_reasoning(_reasoning())
        assert screen.lines == ["Reading a message…"]
        await presenter.handle_token(TokenEvent(content="Hi"))
        assert screen.lines == ["Thought for 0s", "Hi", "Writing…"]
        presenter.handle_reasoning(_reasoning())
        assert screen.lines == ["Thought for 0s", "Hi", "Thinking…"]

    async def test_each_steps_text_is_a_message_of_its_own(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        await presenter.handle_token(TokenEvent(content="First."))
        await presenter.handle_tool_call(_call("1"))
        presenter.handle_tool_result(_result("1"))
        await presenter.handle_token(TokenEvent(content="Second."))
        assert screen.lines == ["First.", "Second.", "Writing…"]

    async def test_nothing_is_live_after_the_answer(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        await presenter.handle_token(TokenEvent(content="42"))
        presenter.handle_response(ResponseEvent(content="42"))
        assert screen.lines == ["42"]

    async def test_an_answer_that_was_not_streamed_is_shown(self) -> None:
        screen = _Screen()
        _TurnPresenter(screen).handle_response(ResponseEvent(content="42"))
        assert screen.lines == ["42"]

    async def test_nothing_is_live_after_an_error(self) -> None:
        screen = _Screen()
        await _TurnPresenter(screen).handle_error(ErrorEvent(content="Rate limit."))
        assert screen.lines == ["✗ Rate limit."]

    async def test_nothing_is_live_once_the_turn_is_stopped(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        presenter.handle_tool_communication(_comm("1", "Training"))
        await presenter.handle_tool_call(_call("1"))
        await presenter.handle_tool_call(_call("2"))
        await presenter.cleanup()
        assert screen.lines == ["Training"]

    async def test_workers_are_not_shown_either(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        presenter.handle_tool_communication(
            ToolCommunicationEvent(content="Splitting", tool_call_id="1", tool_name="task")
        )
        await presenter.handle_tool_call(
            ToolCallEvent(
                tool="task", tool_call_id="1", summary="Comparing", task_summaries=["A", "B"]
            )
        )
        presenter.handle_subagent_event(_subagent_event(0))
        presenter.handle_task_done(_task_done(0))
        presenter.handle_task_done(_task_done(1, success=False))
        assert screen.lines == ["Splitting", "Comparing…"]
        presenter.handle_tool_result(_result("1", is_error=True))
        assert screen.lines == ["Splitting", "Thinking…"]

    async def test_workers_without_an_update_are_named_while_they_run(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        await presenter.handle_tool_call(
            ToolCallEvent(tool="task", tool_call_id="1", summary="Comparing", task_summaries=["A"])
        )
        assert screen.lines == ["Comparing…"]
        presenter.handle_tool_result(_result("1"))
        assert screen.lines == ["Thinking…"]

    async def test_scheduling_background_workers_never_shows_them_as_done(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen)
        await presenter.handle_tool_call(
            ToolCallEvent(
                tool="task",
                tool_call_id="1",
                args={"run_mode": "background"},
                summary="Starting workers",
                task_summaries=["A", "B"],
            )
        )
        assert screen.lines == ["Starting workers…"]
        presenter.handle_tool_result(_result("1"))
        assert screen.lines == ["Thinking…"]


class TestAfterAPause:
    """The tool the user approved was called before the pause, in another presenter."""

    async def test_it_starts_with_the_given_activity_then_thinks(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen, activity="Deleting x", running={"before": "Deleting x"})
        assert screen.lines == ["Deleting x…"]
        presenter.handle_tool_result(_result("before"))
        assert screen.lines == ["Thinking…"]

    @pytest.mark.parametrize(
        ("show_tool_calls", "failure"), [(True, ["Deleting x / ✗ Deleting x"]), (False, [])]
    )
    async def test_its_failure_is_shown_only_with_tool_calls(
        self, show_tool_calls: bool, failure: list[str]
    ) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(
            screen,
            show_tool_calls=show_tool_calls,
            activity="Deleting x",
            running={"before": "Deleting x"},
        )
        presenter.handle_tool_result(_result("before", is_error=True))
        assert screen.lines == [*failure, "Thinking…"]


class TestToolCallsShown:
    async def test_every_call_stays_on_screen(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen, show_tool_calls=True)
        await presenter.handle_tool_call(_call("1", "Loading data"))
        presenter.handle_tool_result(_result("1"))
        await presenter.handle_tool_call(_call("2"))
        presenter.handle_tool_result(_result("2", is_error=True))
        assert screen.lines == ["Loading data", "Training model / ✗ Training model", "Thinking…"]

    async def test_a_failure_is_shown_apart_from_the_update(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen, show_tool_calls=True)
        presenter.handle_tool_communication(_comm("1", "Trying again"))
        await presenter.handle_tool_call(_call("1"))
        presenter.handle_tool_result(_result("1", is_error=True))
        assert screen.lines == ["Trying again / ✗ Training model", "Thinking…"]

    async def test_workers_are_shown_with_their_update(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen, show_tool_calls=True)
        presenter.handle_tool_communication(
            ToolCommunicationEvent(content="Splitting", tool_call_id="1", tool_name="task")
        )
        await presenter.handle_tool_call(
            ToolCallEvent(
                tool="task",
                tool_call_id="1",
                args={"communication": "Splitting"},
                task_summaries=["A", "B"],
            )
        )
        assert screen.lines == ["Splitting + A + B…"]

    async def test_the_update_of_a_tool_that_is_never_shown_is_text(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen, show_tool_calls=True)
        presenter.handle_tool_communication(
            ToolCommunicationEvent(
                content="One question.", tool_call_id="1", tool_name="ask_user_mcq"
            )
        )
        await presenter.handle_tool_call(
            ToolCallEvent(tool="ask_user_mcq", tool_call_id="1", summary="Asking the target")
        )
        assert screen.lines == ["One question.", "Asking the target…"]

        presenter.handle_tool_result(_result("1", is_error=True))
        assert screen.lines == ["One question. / ✗ Asking the target", "Thinking…"]

    async def test_a_tool_that_is_never_shown_is_only_named_while_it_runs(self) -> None:
        screen = _Screen()
        presenter = _TurnPresenter(screen, show_tool_calls=True)
        await presenter.handle_tool_call(
            ToolCallEvent(tool="ask_user_mcq", tool_call_id="1", summary="Asking the target")
        )
        assert screen.lines == ["Asking the target…"]
        presenter.handle_tool_result(_result("1"))
        assert screen.lines == ["Thinking…"]
