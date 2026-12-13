"""Unit tests for _TurnPresenter (opendatasci._tui.chat.presenter)."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from opendatasci._tui.chat.presenter import _TurnPresenter, apply_usage_event
from opendatasci.streaming.events import (
    ImageRenderEvent,
    ReasoningEvent,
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
    ui.add_thinking_block.return_value = MagicMock()
    return ui


def _reasoning(content: str = "let me think") -> ReasoningEvent:
    return ReasoningEvent(content=content)


# ---------------------------------------------------------------------------
# Thinking-block spinner
# ---------------------------------------------------------------------------


class TestThinkingBlockSpinner:
    def test_spinner_shown_on_init(self) -> None:
        ui = _make_ui()
        _TurnPresenter(ui, show_tool_calls=True)
        ui.add_thinking_block.assert_called_once()

    async def test_spinner_reshown_after_tool_result(self) -> None:
        # The spinner is dismissed by tool_call and must reappear after tool_result.
        ui = _make_ui()
        eph = MagicMock()
        ui.add_ephemeral_block.return_value = eph
        p = _TurnPresenter(ui, show_tool_calls=True)
        await p.handle_tool_call(
            ToolCallEvent(
                tool="execute",
                tool_call_id="tc1",
                summary="",
            )
        )
        ui.add_thinking_block.reset_mock()
        p.handle_tool_result(ToolResultEvent(tool_call_id="tc1"))
        ui.add_thinking_block.assert_called_once()


# ---------------------------------------------------------------------------
# handle_reasoning
# ---------------------------------------------------------------------------


class TestHandleReasoning:
    def test_does_not_create_thinking_message_bubble(self) -> None:
        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        p.handle_reasoning(_reasoning("I am thinking hard"))
        thinking_calls = [c for c in ui.add_message.call_args_list if c.args[0] == "thinking"]
        assert len(thinking_calls) == 0

    def test_thinking_block_not_dismissed_on_reasoning(self) -> None:
        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        block = ui.add_thinking_block.return_value
        p.handle_reasoning(_reasoning("x"))
        block.dismiss.assert_not_called()

    def test_thinking_start_recorded_only_on_first_chunk(self) -> None:
        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        p.handle_reasoning(_reasoning("a"))
        first_start = p._thinking_start
        p.handle_reasoning(_reasoning("b"))
        assert p._thinking_start == first_start


# ---------------------------------------------------------------------------
# cleanup — thinking message finalised correctly
# ---------------------------------------------------------------------------


class TestCleanup:
    async def test_cleanup_finalises_thinking_block_with_summary(self) -> None:
        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        block = ui.add_thinking_block.return_value
        p.handle_reasoning(_reasoning("pondering"))
        await p.cleanup()
        block.finish.assert_called_once()
        summary_arg = block.finish.call_args.args[0]
        assert "Thought for" in summary_arg

    async def test_cleanup_dismisses_thinking_block_when_no_reasoning(self) -> None:
        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        block = ui.add_thinking_block.return_value
        await p.cleanup()
        block.dismiss.assert_called_once()
        block.finish.assert_not_called()


# ---------------------------------------------------------------------------
# handle_usage
# ---------------------------------------------------------------------------


class TestApplyUsageEvent:
    def _usage(self, **kwargs: object) -> UsageEvent:
        return UsageEvent(**kwargs)  # type: ignore[arg-type]

    def test_context_tokens_is_input_plus_output(self) -> None:
        bar = MagicMock()
        apply_usage_event(self._usage(input_tokens=1200, output_tokens=300), bar)
        bar.update_context.assert_called_once_with(1500, None)

    def test_cache_read_tokens_forwarded(self) -> None:
        bar = MagicMock()
        apply_usage_event(
            self._usage(input_tokens=1000, output_tokens=200, cache_read_tokens=600), bar
        )
        bar.update_context.assert_called_once_with(1200, 600)

    def test_missing_token_keys_yields_none_context(self) -> None:
        bar = MagicMock()
        apply_usage_event(self._usage(), bar)
        bar.update_context.assert_called_once_with(None, None)

    def test_missing_cache_key_yields_none_cached(self) -> None:
        bar = MagicMock()
        apply_usage_event(self._usage(input_tokens=500, output_tokens=100), bar)
        _, cached = bar.update_context.call_args.args
        assert cached is None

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


class TestDisplayFalse:
    def _setup(self) -> tuple[_TurnPresenter, MagicMock]:
        ui = _make_ui()
        eph = MagicMock()
        eph.is_running.return_value = True
        ui.add_ephemeral_block.return_value = eph
        return _TurnPresenter(ui, show_tool_calls=True), ui

    async def test_no_ephemeral_block_created_for_hidden_tool(self) -> None:
        p, ui = self._setup()
        await p.handle_tool_call(_hidden_tool_call())
        ui.add_ephemeral_block.assert_not_called()

    async def test_thinking_block_not_dismissed_for_hidden_tool(self) -> None:
        p, ui = self._setup()
        thinking = ui.add_thinking_block.return_value
        await p.handle_tool_call(_hidden_tool_call())
        thinking.dismiss.assert_not_called()

    async def test_tool_result_for_hidden_tool_does_not_warn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        p, ui = self._setup()
        await p.handle_tool_call(_hidden_tool_call("h1"))
        with caplog.at_level(logging.WARNING):
            p.handle_tool_result(ToolResultEvent(tool_call_id="h1"))
        assert not caplog.records

    async def test_tool_result_for_hidden_tool_does_not_reshow_thinking_block(self) -> None:
        p, ui = self._setup()
        await p.handle_tool_call(_hidden_tool_call("h1"))
        ui.add_thinking_block.reset_mock()
        p.handle_tool_result(ToolResultEvent(tool_call_id="h1"))
        ui.add_thinking_block.assert_not_called()

    async def test_pending_comm_block_kept_as_comm_only_when_tool_is_hidden(self) -> None:
        """No flash: a pre-mounted comm block (unregistered tool_name at comm
        time) must be KEPT when the tool turns out to be hidden — downgraded to
        communication-only (empty label/summary), not dismissed."""
        p, ui = self._setup()
        comm_block = MagicMock()
        comm_block.is_running.return_value = True
        ui.add_ephemeral_block.return_value = comm_block
        # Communication arrives before tool_call (creates a pending ephemeral)
        p.handle_tool_communication(
            ToolCommunicationEvent(
                content="Saving notes…",
                tool_call_id="h1",
                tool_name="internal_action",
            )
        )
        assert ui.add_ephemeral_block.call_count == 1
        # tool_call fires with show_tool_call=False — block survives without a status line
        await p.handle_tool_call(_hidden_tool_call("h1"))
        comm_block.dismiss.assert_not_called()
        comm_block.upgrade.assert_called_once_with("", "")

    async def test_no_update_is_shown_when_the_agent_already_said_what_it_is_doing(
        self,
    ) -> None:
        """The agent's own text covers the step: mounting the update only to
        remove it when the call fires would flash it on screen."""
        p, ui = self._setup()
        await p.handle_token(TokenEvent(content="I'll ask which column to use."))
        p.handle_tool_communication(
            ToolCommunicationEvent(content="Asking…", tool_call_id="h1", tool_name="ask_user_mcq")
        )
        await p.handle_tool_call(_hidden_tool_call("h1"))
        ui.add_ephemeral_block.assert_not_called()

    async def test_comm_for_registered_hidden_tool_creates_comm_only_block(self) -> None:
        """The user must still get updates for hidden tools: their comm
        pre-mounts a communication-only block (empty label, empty summary)."""
        p, ui = self._setup()
        p.handle_tool_communication(
            ToolCommunicationEvent(
                content="Reading dataset notes…",
                tool_call_id="h1",
                tool_name="ask_user_mcq",  # show_tool_call=False in tools_display.py
            )
        )
        ui.add_ephemeral_block.assert_called_once_with("Reading dataset notes…", "", "")

    async def test_full_hidden_tool_lifecycle_shows_narration_without_status_line(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """comm → tool_call → tool_result for a hidden tool: the narration
        block is created once, never dismissed (no flash), finalised on the
        result, and the thinking spinner returns afterwards."""
        import logging

        p, ui = self._setup()
        comm_block = MagicMock()
        comm_block.is_running.return_value = True
        ui.add_ephemeral_block.return_value = comm_block
        p.handle_tool_communication(
            ToolCommunicationEvent(
                content="Profiling…",
                tool_call_id="h1",
                tool_name="ask_user_mcq",  # show_tool_call=False in tools_display.py
            )
        )
        await p.handle_tool_call(ToolCallEvent(tool="ask_user_mcq", tool_call_id="h1", summary=""))
        ui.add_thinking_block.reset_mock()
        with caplog.at_level(logging.WARNING):
            p.handle_tool_result(ToolResultEvent(tool_call_id="h1"))
        ui.add_ephemeral_block.assert_called_once()
        comm_block.dismiss.assert_not_called()
        comm_block.set_done.assert_called_once()
        ui.add_thinking_block.assert_called_once()
        assert not caplog.records

    async def test_visible_tool_after_hidden_tool_still_creates_ephemeral(self) -> None:
        p, ui = self._setup()
        await p.handle_tool_call(_hidden_tool_call("h1"))
        p.handle_tool_result(ToolResultEvent(tool_call_id="h1"))
        ui.add_ephemeral_block.reset_mock()
        await p.handle_tool_call(_visible_tool_call("v1"))
        ui.add_ephemeral_block.assert_called_once()

    async def test_hidden_tool_call_id_cleared_after_result(self) -> None:
        p, _ = self._setup()
        await p.handle_tool_call(_hidden_tool_call("h1"))
        assert "h1" in p._hidden_tool_call_ids
        p.handle_tool_result(ToolResultEvent(tool_call_id="h1"))
        assert "h1" not in p._hidden_tool_call_ids


# ---------------------------------------------------------------------------
# show_tool_calls=False (the default) — only communications are shown
# ---------------------------------------------------------------------------


class TestToolCallsHidden:
    def _setup(self) -> tuple[_TurnPresenter, MagicMock, MagicMock]:
        ui = _make_ui()
        block = MagicMock()
        block.is_running.return_value = True
        ui.add_ephemeral_block.return_value = block
        return _TurnPresenter(ui), ui, block

    async def test_a_tools_communication_is_shown_without_its_status_line(self) -> None:
        p, ui, block = self._setup()
        p.handle_tool_communication(_tool_comm("tc1", "Now checking for missing values…"))
        await p.handle_tool_call(_visible_tool_call("tc1"))
        p.handle_tool_result(ToolResultEvent(tool_call_id="tc1"))

        ui.add_ephemeral_block.assert_called_once_with("Now checking for missing values…", "", "")
        block.upgrade.assert_called_once_with("", "")
        block.set_done.assert_called_once()

    async def test_a_tool_without_communication_shows_nothing(self) -> None:
        p, ui, _ = self._setup()
        await p.handle_tool_call(_visible_tool_call("tc1"))
        p.handle_tool_result(ToolResultEvent(tool_call_id="tc1"))
        ui.add_ephemeral_block.assert_not_called()

    async def test_each_steps_text_starts_a_new_message(self) -> None:
        p, ui, _ = self._setup()
        first = ui.add_message.return_value
        await p.handle_token(_token("The data has 3 tables."))
        await p.handle_tool_call(_visible_tool_call("tc1"))
        p.handle_tool_result(ToolResultEvent(tool_call_id="tc1"))
        await p.handle_token(_token("The orders table is the largest."))

        assert ui.add_message.call_count == 2
        first.finish.assert_awaited_once()

    async def test_an_update_is_shown_after_an_earlier_step_wrote_text(self) -> None:
        p, ui, block = self._setup()
        await p.handle_token(_token("The data has 3 tables."))
        await p.handle_tool_call(_visible_tool_call("tc1"))
        p.handle_tool_result(ToolResultEvent(tool_call_id="tc1"))
        p.handle_tool_communication(_tool_comm("tc2", "Now counting rows per table."))
        await p.handle_tool_call(_visible_tool_call("tc2"))

        ui.add_ephemeral_block.assert_called_once_with("Now counting rows per table.", "", "")
        block.dismiss.assert_not_called()

    async def test_workers_progress_is_still_shown(self) -> None:
        p, ui, _ = self._setup()
        await p.handle_tool_call(
            ToolCallEvent(tool="task", tool_call_id="t1", task_summaries=["Clean the data"])
        )
        ui.add_task_block.assert_called_once()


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


class TestCommunicationSuppressedByNarration:
    def _setup(self) -> tuple[_TurnPresenter, MagicMock]:
        ui = _make_ui()
        eph = MagicMock()
        eph.is_running.return_value = True
        ui.add_ephemeral_block.return_value = eph
        return _TurnPresenter(ui, show_tool_calls=True), ui

    async def test_communication_shown_when_no_narration(self) -> None:
        p, ui = self._setup()
        p.handle_tool_communication(_tool_comm("tc1", "Fetching results…"))
        await p.handle_tool_call(_visible_tool_call("tc1"))
        # The pre-mounted ephemeral is upgraded (not a new add_ephemeral_block call), so
        # check that set_communication was NOT called (comm not cleared).
        eph = ui.add_ephemeral_block.return_value
        eph.set_communication.assert_not_called()

    async def test_communication_suppressed_for_new_block_when_narration_present(self) -> None:
        p, ui = self._setup()
        # Token arrives before tool_call → narration present
        await p.handle_token(_token("Let me run that."))
        p.handle_tool_communication(_tool_comm("tc1", "Fetching results…"))
        ui.add_ephemeral_block.reset_mock()
        await p.handle_tool_call(_visible_tool_call("tc1"))
        # The pre-mounted block is upgraded; check set_communication(None) was called on it
        eph = ui.add_ephemeral_block.return_value
        eph.set_communication.assert_called_once_with(None)

    async def test_communication_suppressed_for_direct_new_block_when_narration_present(
        self,
    ) -> None:
        """No pre-mounted ephemeral but comm buffered: block gets empty comm when narration present."""
        p, ui = self._setup()
        await p.handle_token(_token("Here we go."))
        # Directly buffer comm without pre-mounting (edge case: comm arrived after narration)
        p._comm_buffers["tc1"] = "Running analysis…"
        await p.handle_tool_call(_visible_tool_call("tc1"))
        comm_arg = ui.add_ephemeral_block.call_args.args[0]
        assert comm_arg == ""

    async def test_communication_passed_through_when_no_narration(self) -> None:
        """No narration → comm forwarded verbatim to the new ephemeral block."""
        p, ui = self._setup()
        # Pre-buffer communication without going through a pre-mounted block
        p._comm_buffers["tc1"] = "Running analysis…"
        await p.handle_tool_call(_visible_tool_call("tc1"))
        comm_arg = ui.add_ephemeral_block.call_args.args[0]
        assert comm_arg == "Running analysis…"


# ---------------------------------------------------------------------------
# handle_tool_result — success vs error dispatch
# ---------------------------------------------------------------------------


def _tool_result(tool_call_id: str, *, is_error: bool = False) -> ToolResultEvent:
    return ToolResultEvent(content="output", tool_call_id=tool_call_id, is_error=is_error)


class TestToolResultErrorHandling:
    def _setup(self) -> tuple[_TurnPresenter, MagicMock]:
        ui = _make_ui()
        eph = MagicMock()
        eph.is_running.return_value = True
        ui.add_ephemeral_block.return_value = eph
        return _TurnPresenter(ui, show_tool_calls=True), ui

    async def test_successful_result_calls_set_done(self) -> None:
        p, ui = self._setup()
        eph = ui.add_ephemeral_block.return_value
        await p.handle_tool_call(_visible_tool_call("tc1"))
        p.handle_tool_result(_tool_result("tc1", is_error=False))
        eph.set_done.assert_called_once()
        eph.set_error.assert_not_called()

    async def test_error_result_calls_set_error(self) -> None:
        p, ui = self._setup()
        eph = ui.add_ephemeral_block.return_value
        await p.handle_tool_call(_visible_tool_call("tc1"))
        p.handle_tool_result(_tool_result("tc1", is_error=True))
        eph.set_error.assert_called_once()
        eph.set_done.assert_not_called()

    async def test_missing_is_error_key_defaults_to_set_done(self) -> None:
        p, ui = self._setup()
        eph = ui.add_ephemeral_block.return_value
        await p.handle_tool_call(_visible_tool_call("tc1"))
        p.handle_tool_result(ToolResultEvent(content="output", tool_call_id="tc1"))
        eph.set_done.assert_called_once()
        eph.set_error.assert_not_called()

    async def test_spinner_reshown_after_error_result(self) -> None:
        p, ui = self._setup()
        await p.handle_tool_call(_visible_tool_call("tc1"))
        ui.add_thinking_block.reset_mock()
        p.handle_tool_result(_tool_result("tc1", is_error=True))
        ui.add_thinking_block.assert_called_once()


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

    async def test_task_replaces_pre_mounted_ephemeral(self) -> None:
        """When tool_communication arrives before the tool_call, a placeholder
        ephemeral is pre-mounted.  For task the placeholder must be
        dismissed and replaced with a proper worker block."""
        ui = _make_ui()
        pre_mount = MagicMock()
        pre_mount.is_running.return_value = True
        task_block = MagicMock()
        ui.add_ephemeral_block.return_value = pre_mount
        ui.add_task_block.return_value = task_block
        p = _TurnPresenter(ui, show_tool_calls=True)

        p.handle_tool_communication(_tool_comm("sw1", "Preparing…"))
        assert pre_mount in p._ephemerals

        await p.handle_tool_call(_task_call("sw1", ["Task A"]))

        pre_mount.dismiss.assert_called_once()
        assert pre_mount not in p._ephemerals
        assert p._ephemerals_by_id["sw1"] is task_block


# ---------------------------------------------------------------------------
# tool_communication forwarded to already-running block
# ---------------------------------------------------------------------------


class TestToolCommunicationToRunningBlock:
    def test_set_communication_forwarded_when_block_is_running(self) -> None:
        """Once a tool block is mounted and running, subsequent comm chunks must
        be forwarded to it via set_communication so the user sees them stream in."""
        ui = _make_ui()
        running_block = MagicMock()
        running_block.is_running.return_value = True
        ui.add_ephemeral_block.return_value = running_block
        p = _TurnPresenter(ui, show_tool_calls=True)

        # Pre-mount the ephemeral by first sending a comm so the block is registered.
        p.handle_tool_communication(_tool_comm("tc1", "first"))
        # A second comm chunk for the same tool_call_id must route to set_communication.
        p.handle_tool_communication(_tool_comm("tc1", "second"))

        running_block.set_communication.assert_called_once_with("second")

    async def test_set_communication_not_forwarded_when_block_finished(self) -> None:
        """If the block has finished running, no further communication should be pushed."""
        ui = _make_ui()
        finished_block = MagicMock()
        finished_block.is_running.return_value = False
        ui.add_ephemeral_block.return_value = finished_block
        p = _TurnPresenter(ui, show_tool_calls=True)

        p.handle_tool_communication(_tool_comm("tc1", "first"))
        p.handle_tool_communication(_tool_comm("tc1", "second"))

        finished_block.set_communication.assert_not_called()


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
# handle_tool_communication — calls _finish_thinking (Fix 2)
# ---------------------------------------------------------------------------


class TestToolCommunicationFinishesThinking:
    def _setup(self) -> tuple[_TurnPresenter, MagicMock, MagicMock]:
        ui = _make_ui()
        eph = MagicMock()
        eph.is_running.return_value = True
        ui.add_ephemeral_block.return_value = eph
        p = _TurnPresenter(ui, show_tool_calls=True)
        block = ui.add_thinking_block.return_value
        return p, ui, block

    def test_finish_with_summary_called_when_had_reasoning(self) -> None:
        """If reasoning was received, tool_communication must call finish() (not dismiss())."""
        p, _, block = self._setup()
        p.handle_reasoning(_reasoning("thinking hard"))
        p.handle_tool_communication(_tool_comm("tc1", "Loading data..."))
        block.finish.assert_called_once()
        block.dismiss.assert_not_called()

    def test_dismiss_called_when_no_reasoning(self) -> None:
        """Without any prior reasoning, tool_communication must call dismiss() (not finish())."""
        p, _, block = self._setup()
        p.handle_tool_communication(_tool_comm("tc1", "Loading data..."))
        block.dismiss.assert_called_once()
        block.finish.assert_not_called()

    def test_thinking_block_cleared_after_tool_communication(self) -> None:
        """After handle_tool_communication, _thinking_block must be None (idempotent)."""
        p, _, _ = self._setup()
        p.handle_tool_communication(_tool_comm("tc1", "Loading..."))
        assert p._thinking_block is None

    def test_second_tool_communication_does_not_double_dismiss(self) -> None:
        """A second comm event for a different tool_call_id must not crash (block already gone)."""
        p, ui, block = self._setup()
        eph2 = MagicMock()
        eph2.is_running.return_value = True
        ui.add_ephemeral_block.return_value = eph2
        p.handle_tool_communication(_tool_comm("tc1", "First..."))
        # Thinking block already None at this point; second comm must not raise.
        p.handle_tool_communication(_tool_comm("tc2", "Second..."))
        block.dismiss.assert_called_once()


# ---------------------------------------------------------------------------
# uncorrelated tool_result
# ---------------------------------------------------------------------------


class TestUncorrelatedToolResult:
    def test_unknown_tool_call_id_logs_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """A tool_result event with a tool_call_id that was never registered must
        be logged at WARNING level so operators can spot a stream-routing bug,
        but it must NOT raise — ephemerals are left running until cleanup()."""
        import logging

        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        with caplog.at_level(logging.WARNING, logger="opendatasci._tui.chat.presenter"):
            p.handle_tool_result(ToolResultEvent(tool_call_id="ghost-id"))
        assert any("uncorrelated" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# handle_image_render
# ---------------------------------------------------------------------------


class TestHandleImageRender:
    def test_delegates_path_and_caption_to_ui(self) -> None:
        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        p.handle_image_render(
            ImageRenderEvent(path="/ws/chart.png", caption="Revenue", tool_call_id="tc1")
        )
        ui.add_image_block.assert_called_once_with("/ws/chart.png", "Revenue")

    def test_empty_caption_forwarded_as_is(self) -> None:
        ui = _make_ui()
        p = _TurnPresenter(ui, show_tool_calls=True)
        p.handle_image_render(ImageRenderEvent(path="/ws/chart.png", caption=""))
        ui.add_image_block.assert_called_once_with("/ws/chart.png", "")
