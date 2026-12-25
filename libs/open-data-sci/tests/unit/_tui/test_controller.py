"""Unit tests for opendatasci._tui.controller."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest

from opendatasci._tui.chat.file_refs import (
    PasteAttachment,
    _build_agent_query,
    _build_user_display,
    _discover_files,
    _FileRef,
    _find_at_fragment,
    _find_slash_fragment,
    _parse_file_refs,
    _split_existing_file_refs,
)
from opendatasci._tui.controller import CLIController
from opendatasci._tui.style import theme as _theme
from opendatasci.agents.agents import Invocation
from opendatasci.agents.desktop_sessions import DesktopConversation
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS, Provider
from opendatasci.memory.messages import MessageOrigin
from opendatasci.streaming import (
    AgentStreamEvent,
    ApprovalRequiredEvent,
    ErrorEvent,
    ReasoningEvent,
    ResponseEvent,
    TaskDoneEvent,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
    UsageEvent,
)

# ---------------------------------------------------------------------------
# Pure parsing helpers
# ---------------------------------------------------------------------------


class TestParseFileRefs:
    def test_plain_text_returns_no_refs(self) -> None:
        clean, refs = _parse_file_refs("hello world")
        assert clean == "hello world"
        assert refs == []

    def test_single_at_ref_stripped_from_text(self) -> None:
        clean, refs = _parse_file_refs("look at @README.md")
        assert "@README.md" not in clean
        assert len(refs) == 1
        assert refs[0]._path == "README.md"

    def test_at_ref_no_line_range_syntax(self) -> None:
        # The :L1-L2 syntax is no longer supported; the colon becomes part
        # of the path token and is parsed as a single ref with a colon in its name.
        clean, refs = _parse_file_refs("see @src/foo.py")
        assert len(refs) == 1
        assert refs[0]._path == "src/foo.py"

    def test_multiple_refs_all_captured(self) -> None:
        clean, refs = _parse_file_refs("@a.py and @b.py")
        assert len(refs) == 2
        assert {r._path for r in refs} == {"a.py", "b.py"}

    def test_only_ref_no_text_gives_empty_clean(self) -> None:
        clean, refs = _parse_file_refs("@file.csv")
        assert clean == ""
        assert len(refs) == 1


class TestFileRefProperties:
    def test_display_name_returns_basename(self) -> None:
        ref = _FileRef("path/to/file.py")
        assert ref.display_name == "file.py"

    def test_display_name_simple_filename(self) -> None:
        ref = _FileRef("data.csv")
        assert ref.display_name == "data.csv"


class TestBuildUserDisplay:
    def test_plain_text_escaped(self) -> None:
        result = _build_user_display("hello [world]", [])
        # Rich escape_markup prepends \ before [, preventing markup interpretation
        assert r"\[world]" in result
        assert "hello" in result

    def test_refs_shown_as_filename_pills(self) -> None:
        ref = _FileRef("data.csv")
        result = _build_user_display("", [ref])
        assert "data.csv" in result

    def test_ref_and_text_combined(self) -> None:
        ref = _FileRef("foo.py")
        result = _build_user_display("check this", [ref])
        assert "foo.py" in result
        assert "check this" in result


class TestBuildAgentQuery:
    def test_no_refs_returns_clean_text(self) -> None:
        result = _build_agent_query("what is this?", [])
        assert result == "what is this?"

    def test_with_refs_adds_file_attachment_tags(self) -> None:
        ref = _FileRef("data.csv")
        result = _build_agent_query("analyse", [ref])
        assert "<file_attachment" in result
        assert "data.csv" in result
        assert "analyse" in result

    def test_no_lines_attr_in_tag(self) -> None:
        ref = _FileRef("foo.py")
        result = _build_agent_query("", [ref])
        assert "lines=" not in result

    def test_empty_text_only_attachment(self) -> None:
        ref = _FileRef("x.py")
        result = _build_agent_query("", [ref])
        assert result.startswith("<file_attachment")


class TestSplitExistingFileRefs:
    def test_existing_file_goes_to_existing(self, tmp_path: Path) -> None:
        f = tmp_path / "real.csv"
        f.write_text("a,b")
        ref = _FileRef(str(f))
        existing, missing = _split_existing_file_refs([ref])
        assert ref in existing
        assert missing == []

    def test_missing_file_goes_to_missing(self) -> None:
        ref = _FileRef("/no/such/file.csv")
        existing, missing = _split_existing_file_refs([ref])
        assert existing == []
        assert ref in missing

    def test_directory_treated_as_missing(self, tmp_path: Path) -> None:
        ref = _FileRef(str(tmp_path))
        existing, missing = _split_existing_file_refs([ref])
        assert existing == []
        assert ref in missing


# ---------------------------------------------------------------------------
# Fragment detection helpers
# ---------------------------------------------------------------------------


class TestFindSlashFragment:
    def test_slash_prefix_returned(self) -> None:
        assert _find_slash_fragment("/cle") == "/cle"

    def test_full_command_returned(self) -> None:
        assert _find_slash_fragment("/clear") == "/clear"

    def test_slash_with_space_returns_none(self) -> None:
        assert _find_slash_fragment("/clear foo") is None

    def test_no_slash_returns_none(self) -> None:
        assert _find_slash_fragment("hello") is None

    def test_empty_string_returns_none(self) -> None:
        assert _find_slash_fragment("") is None


class TestFindAtFragment:
    def test_at_prefix_returns_fragment_and_position(self) -> None:
        result = _find_at_fragment("@dat")
        assert result is not None
        fragment, pos = result
        assert fragment == "dat"
        assert pos == 0

    def test_at_in_middle_of_text(self) -> None:
        result = _find_at_fragment("look at @file")
        assert result is not None
        fragment, pos = result
        assert fragment == "file"
        assert pos == 8

    def test_colon_in_fragment_still_returns_result(self) -> None:
        # The :L1-L2 syntax is gone; colons are now treated as part of the
        # fragment (completion will simply find no matching files and hide).
        result = _find_at_fragment("@file.py:L1")
        assert result is not None
        fragment, pos = result
        assert fragment == "file.py:L1"
        assert pos == 0

    def test_no_at_returns_none(self) -> None:
        assert _find_at_fragment("no reference here") is None

    def test_fragment_stops_at_space(self) -> None:
        result = _find_at_fragment("@foo bar")
        assert result is not None
        fragment, _ = result
        assert fragment == "foo"


class TestDiscoverFiles:
    def test_finds_files_in_cwd(self, tmp_path: Path) -> None:
        (tmp_path / "alpha.csv").write_text("")
        (tmp_path / "beta.csv").write_text("")
        with patch("opendatasci._tui.controller.Path.cwd", return_value=tmp_path):
            matches = _discover_files("")
        assert "alpha.csv" in matches
        assert "beta.csv" in matches

    def test_filters_by_prefix(self, tmp_path: Path) -> None:
        (tmp_path / "alpha.csv").write_text("")
        (tmp_path / "beta.csv").write_text("")
        with patch("opendatasci._tui.controller.Path.cwd", return_value=tmp_path):
            matches = _discover_files("al")
        assert "alpha.csv" in matches
        assert "beta.csv" not in matches

    def test_hidden_files_excluded_by_default(self, tmp_path: Path) -> None:
        (tmp_path / ".hidden").write_text("")
        (tmp_path / "visible.txt").write_text("")
        with patch("opendatasci._tui.controller.Path.cwd", return_value=tmp_path):
            matches = _discover_files("")
        assert "visible.txt" in matches
        assert ".hidden" not in matches

    def test_hidden_files_included_when_prefix_is_dot(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("")
        with patch("opendatasci._tui.controller.Path.cwd", return_value=tmp_path):
            matches = _discover_files(".")
        assert ".env" in matches

    def test_directories_get_trailing_slash(self, tmp_path: Path) -> None:
        (tmp_path / "subdir").mkdir()
        with patch("opendatasci._tui.controller.Path.cwd", return_value=tmp_path):
            matches = _discover_files("")
        assert "subdir/" in matches

    def test_non_existent_search_dir_returns_empty(self) -> None:
        matches = _discover_files("nonexistent_dir/file")
        assert matches == []

    def test_capped_at_ten_results(self, tmp_path: Path) -> None:
        for i in range(15):
            (tmp_path / f"file{i}.csv").write_text("")
        with patch("opendatasci._tui.controller.Path.cwd", return_value=tmp_path):
            matches = _discover_files("")
        assert len(matches) == 10


# ---------------------------------------------------------------------------
# PasteAttachment — data model
# ---------------------------------------------------------------------------


class TestPasteAttachment:
    def test_line_count_single_line(self) -> None:
        a = PasteAttachment("hello")
        assert a._line_count == 1

    def test_line_count_multiline(self) -> None:
        a = PasteAttachment("line1\nline2\nline3")
        assert a._line_count == 3

    def test_display_label_singular(self) -> None:
        a = PasteAttachment("only one line")
        assert a.display_label == "Text: 1 line"

    def test_display_label_plural(self) -> None:
        a = PasteAttachment("a\nb")
        assert a.display_label == "Text: 2 lines"

    def test_pill_markup_contains_label(self) -> None:
        a = PasteAttachment("x\ny\nz")
        assert "Text: 3 lines" in a.pill_markup

    def test_xml_tag_wraps_content(self) -> None:
        a = PasteAttachment("def foo():\n    pass")
        assert a.xml_tag.startswith("<pasted_content>")
        assert "def foo():" in a.xml_tag
        assert a.xml_tag.endswith("</pasted_content>")

    def test_content_preserved_exactly(self) -> None:
        text = "a\nb\nc"
        a = PasteAttachment(text)
        assert a._content == text


# ---------------------------------------------------------------------------
# CLIController — paste attachment
# ---------------------------------------------------------------------------


class TestPasteAttachmentController:
    def test_on_paste_stores_attachment(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("line1\nline2")
        assert controller._paste_attachment is not None
        assert controller._paste_attachment._line_count == 2

    def test_on_paste_calls_show_attachment(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("a\nb\nc")
        mock_ui.show_attachment.assert_called_once_with("Text: 3 lines")

    def test_clear_paste_attachment_removes_it(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("a\nb")
        controller.clear_paste_attachment()
        assert controller._paste_attachment is None
        mock_ui.hide_attachment.assert_called_once()

    def test_clear_paste_attachment_noop_when_none(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.clear_paste_attachment()  # should not raise
        mock_ui.hide_attachment.assert_not_called()

    async def test_on_submit_includes_attachment_in_query(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("def foo():\n    pass")
        action, query = await controller.on_submit("explain this")
        assert action == "run"
        assert "<pasted_content>" in query
        assert "def foo():" in query

    async def test_on_submit_pill_shown_in_display(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("x\ny")
        await controller.on_submit("look")
        # The user bubble is the last add_message("user", ...) call.
        user_calls = [c for c in mock_ui.add_message.call_args_list if c[0][0] == "user"]
        assert user_calls, "No user message was added"
        display_arg = user_calls[-1][0][1]
        assert "Text: 2 lines" in display_arg

    async def test_on_submit_clears_attachment_afterward(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("a\nb")
        await controller.on_submit("query")
        assert controller._paste_attachment is None

    async def test_on_submit_attachment_only_no_text(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("code\nhere")
        action, query = await controller.on_submit("")
        assert action == "run"
        assert "<pasted_content>" in query

    async def test_on_submit_hides_attachment_bar(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_paste("a\nb")
        await controller.on_submit("q")
        mock_ui.hide_attachment.assert_called()


# ---------------------------------------------------------------------------
# CLIController — input change handling
# ---------------------------------------------------------------------------


class TestOnInputChanged:
    def test_completing_flag_skips_and_resets(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.suppress_next_input_change()
        result = controller.on_input_changed("anything")
        assert result is True
        assert controller.is_suppressing_input_change is False
        mock_ui.show_completion.assert_not_called()

    def test_slash_fragment_shows_completion(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_input_changed("/cl")
        mock_ui.show_completion.assert_called_once()
        assert controller.has_completion_matches
        # Cycling replaces the whole input with the matched command, which is
        # slash-mode behavior (file-mode only inserts at the "@" position) —
        # a behavioral stand-in for asserting the internal mode directly.
        controller.cycle_completion("/cl", direction=1)
        new_value = mock_ui.set_input_value.call_args.args[0]
        assert new_value.startswith("/cl")

    def test_exact_slash_command_hides_completion(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        # Popup visible from a previous partial fragment ("/c" matches several).
        controller.on_input_changed("/c")
        assert controller.has_completion_matches
        mock_ui.reset_mock()
        # Finishing the exact, unique command should hide the popup.
        controller.on_input_changed("/clear")
        mock_ui.hide_completion.assert_called()

    def test_at_fragment_with_matches_shows_completion(
        self, controller: CLIController, mock_ui: MagicMock, tmp_path: Path
    ) -> None:
        (tmp_path / "data.csv").write_text("")
        with patch("opendatasci._tui.chat.completion._discover_files", return_value=["data.csv"]):
            controller.on_input_changed("@data")
        mock_ui.show_completion.assert_called_once()
        assert controller.has_completion_matches
        # Cycling inserts the match at the "@" position rather than replacing
        # the whole input, which is file-mode behavior.
        controller.cycle_completion("@data", direction=1)
        mock_ui.set_input_value.assert_called_with("@data.csv", 9)

    def test_at_fragment_no_matches_hides_completion(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        # Popup visible from a previous @-scan that had results.
        with patch("opendatasci._tui.chat.completion._discover_files", return_value=["data.csv"]):
            controller.on_input_changed("@data")
        assert controller.has_completion_matches
        mock_ui.reset_mock()
        with patch("opendatasci._tui.chat.completion._discover_files", return_value=[]):
            controller.on_input_changed("@nonexistent")
        mock_ui.hide_completion.assert_called()

    def test_plain_text_hides_completion(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        # Popup visible before the user switches to plain text.
        with patch("opendatasci._tui.chat.completion._discover_files", return_value=["data.csv"]):
            controller.on_input_changed("@data")
        assert controller.has_completion_matches
        mock_ui.reset_mock()
        controller.on_input_changed("hello world")
        mock_ui.hide_completion.assert_called()

    def test_no_ui_call_when_completion_not_showing(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        # Popup was never shown; hide_completion on the UI adapter must NOT be
        # called so we avoid a gratuitous CompletionPopup.update("") re-render on
        # every regular keystroke.
        controller.on_input_changed("hello world")
        mock_ui.hide_completion.assert_not_called()


# ---------------------------------------------------------------------------
# CLIController — completion
# ---------------------------------------------------------------------------


class TestCompletion:
    def test_has_completion_matches_false_when_empty(self, controller: CLIController) -> None:
        assert controller.has_completion_matches is False

    def test_has_completion_matches_true_when_populated(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_input_changed("/c")
        assert controller.has_completion_matches is True

    def test_cycle_completion_no_matches_returns_false(self, controller: CLIController) -> None:
        assert controller.cycle_completion("", direction=1) is False

    def test_cycle_completion_slash_mode_sets_input(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        # "/c" matches (in registry order): cancel-all-messages, cancel-message,
        # clear, compact.
        controller.on_input_changed("/c")
        controller.cycle_completion("/c", direction=1)
        mock_ui.set_input_value.assert_called_once_with(
            "/cancel-all-messages", len("/cancel-all-messages")
        )
        assert controller.is_suppressing_input_change is True

    def test_cycle_completion_up_from_start_wraps_to_last(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_input_changed("/c")
        controller.cycle_completion("/c", direction=-1)
        # Wrapping up from the start selects the last of the "/c" matches:
        # cancel-all-messages, cancel-message, clear, compact, config.
        mock_ui.set_input_value.assert_called_once_with("/config", len("/config"))

    def test_cycle_completion_file_mode_updates_input(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        with patch("opendatasci._tui.chat.completion._discover_files", return_value=["data.csv"]):
            controller.on_input_changed("@")  # "@" at position 0
        controller.cycle_completion("@", direction=1)
        mock_ui.set_input_value.assert_called_once_with("@data.csv", 9)

    def test_hide_completion_clears_all_state(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.on_input_changed("/c")
        assert controller.has_completion_matches
        controller.hide_completion()
        assert controller.has_completion_matches is False
        mock_ui.hide_completion.assert_called_once()

    def test_hide_completion_swallows_ui_error(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        mock_ui.hide_completion.side_effect = RuntimeError("boom")
        controller.hide_completion()  # should not raise


# ---------------------------------------------------------------------------
# CLIController — submit
# ---------------------------------------------------------------------------


class TestOnSubmit:
    async def test_empty_submit_returns_noop(self, controller: CLIController) -> None:
        action, payload = await controller.on_submit("")
        assert action == ""
        assert payload == ""

    async def test_slash_quit_returns_quit(self, controller: CLIController) -> None:
        action, _ = await controller.on_submit("/exit")
        assert action == "quit"

    async def test_slash_clear_returns_empty_action(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        action, _ = await loaded_controller.on_submit("/clear")
        assert action == ""
        mock_ui.clear_messages.assert_called()

    async def test_unknown_slash_command_shows_error(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.on_submit("/nonexistent")
        mock_ui.add_message.assert_called()
        call_args = mock_ui.add_message.call_args
        assert "Unknown command" in call_args[0][1]

    async def test_agent_running_queues_message_instead_of_running(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._agent_running = True
        action, _ = await controller.on_submit("do something")
        assert action == ""
        mock_ui.set_input_placeholder.assert_not_called()

    async def test_agent_running_pins_message_in_ui(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._agent_running = True
        await controller.on_submit("do something")
        mock_ui.add_pending_message.assert_called_once_with("do something")
        assert len(controller._pending_queue) == 1

    async def test_normal_query_returns_run(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        action, query = await controller.on_submit("analyse the data")
        assert action == "run"
        assert query == "analyse the data"
        mock_ui.add_message.assert_called_with("user", "analyse the data")

    async def test_query_with_missing_ref_shows_warning(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        action, _ = await controller.on_submit("@/nonexistent/ghost.csv")
        mock_ui.add_message.assert_called()
        warning_calls = [
            c for c in mock_ui.add_message.call_args_list if "File not found" in str(c)
        ]
        assert warning_calls

    async def test_awaiting_choice_empty_is_noop(self, controller: CLIController) -> None:
        controller._awaiting_choice = True
        action, _ = await controller.on_submit("")
        assert action == ""

    async def test_awaiting_choice_quit_slash_exits(self, controller: CLIController) -> None:
        controller._awaiting_choice = True
        controller._pending_choices = ["yes", "no"]
        action, _ = await controller.on_submit("/exit")
        assert action == "quit"

    async def test_awaiting_choice_routes_answer_as_resume_input(
        self, controller: CLIController, mock_service: MagicMock
    ) -> None:
        controller._service = mock_service
        controller._awaiting_choice = True
        controller._pending_choices = ["yes", "no"]
        controller._other_choice_label = None
        action, payload = await controller.on_submit("A")
        assert action == "resume_input"
        assert payload == "yes"


# ---------------------------------------------------------------------------
# CLIController — command approval flow
# ---------------------------------------------------------------------------


class TestApprovalFlow:
    async def _dispatch(self, controller: CLIController, heads_up: str = "") -> None:
        event = ApprovalRequiredEvent(
            command="rm tmp.txt", description="Deletes tmp.txt.", heads_up=heads_up
        )
        await controller._dispatch_stream_event(event, MagicMock())

    async def test_approval_event_shows_prompt_and_sets_flag(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await self._dispatch(controller, heads_up="File is gone for good.")
        mock_ui.show_approval_prompt.assert_called_once_with(
            "Deletes tmp.txt.", "File is gone for good."
        )
        assert controller.awaiting_approval is True

    async def test_resume_with_approval_yes_shows_yes(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await self._dispatch(controller)
        await controller.resume_with_approval(True)
        assert controller.awaiting_approval is False
        mock_ui.add_message.assert_any_call("user", "Yes")

    async def test_resume_with_approval_no_shows_no(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await self._dispatch(controller)
        await controller.resume_with_approval(False)
        assert controller.awaiting_approval is False
        mock_ui.add_message.assert_any_call("user", "No")

    async def test_typed_input_is_ignored_while_awaiting_approval(
        self, controller: CLIController
    ) -> None:
        controller._awaiting_approval = True
        action, payload = await controller.on_submit("run it anyway")
        assert (action, payload) == ("", "")

    async def test_exit_still_quits_while_awaiting_approval(
        self, controller: CLIController
    ) -> None:
        controller._awaiting_approval = True
        action, _ = await controller.on_submit("/exit")
        assert action == "quit"

    async def test_clear_conv_clears_awaiting_approval(
        self, loaded_controller: CLIController
    ) -> None:
        loaded_controller._awaiting_approval = True
        await loaded_controller.clear_conv()
        assert loaded_controller.awaiting_approval is False


# ---------------------------------------------------------------------------
# CLIController — actions
# ---------------------------------------------------------------------------


class TestClearConv:
    async def test_clear_conv_clears_messages_without_showing_the_command(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.clear_conv()
        mock_ui.clear_messages.assert_called_once()
        mock_ui.add_message.assert_not_called()

    async def test_clear_conv_calls_service_clear_context(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        await loaded_controller.clear_conv()
        mock_service.clear_context.assert_awaited_once()

    async def test_clear_conv_swallows_service_error(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        mock_service.clear_context.side_effect = RuntimeError("oops")
        await loaded_controller.clear_conv()  # should not raise
        mock_ui.clear_messages.assert_called_once()

    async def test_clear_conv_stops_running_agent(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        loaded_controller._agent_running = True
        await loaded_controller.clear_conv()
        mock_ui.stop_agent.assert_called_once()

    async def test_clear_conv_does_not_stop_idle_agent(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await loaded_controller.clear_conv()
        mock_ui.stop_agent.assert_not_called()


class TestCompact:
    async def test_compact_no_service_does_nothing(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.compact()
        mock_ui.clear_messages.assert_not_called()
        mock_ui.add_message.assert_not_called()

    async def test_compact_success_clears_and_shows_command(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        mock_service.compact_chat_history = AsyncMock(return_value="key findings")
        await loaded_controller.compact()
        mock_ui.clear_messages.assert_called_once()
        mock_ui.add_message.assert_called_once_with("user", "/compact")

    async def test_compact_failure_does_not_clear_or_show_anything(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        mock_service.compact_chat_history = AsyncMock(side_effect=RuntimeError("timeout"))
        await loaded_controller.compact()  # should not raise
        mock_ui.clear_messages.assert_not_called()
        mock_ui.add_message.assert_not_called()

    async def test_compact_stops_turn_status_bar(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        timer = mock_ui.add_turn_status_bar.return_value
        await loaded_controller.compact()
        timer.stop.assert_called_once()

    async def test_compact_shows_compacting_until_done(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        indicator = mock_ui.add_progress_indicator.return_value

        async def compact(instructions: str | None = None) -> str:
            mock_ui.add_progress_indicator.assert_called_once_with("Compacting")
            indicator.dismiss.assert_not_called()
            return "summary"

        mock_service.compact_chat_history = AsyncMock(side_effect=compact)
        await loaded_controller.compact()
        indicator.dismiss.assert_called_once()

    async def test_compact_failure_removes_compacting(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        mock_service.compact_chat_history = AsyncMock(side_effect=RuntimeError("timeout"))
        await loaded_controller.compact()
        mock_ui.add_progress_indicator.return_value.dismiss.assert_called_once()


class TestShowHelp:
    async def test_show_help_includes_all_commands(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.show_help()
        content = mock_ui.add_message.call_args[0][1]
        for cmd in [
            "/help",
            "/clear",
            "/compact",
            "/ls-workspace",
            "/models",
            "/config",
            "/settings",
            "/exit",
        ]:
            assert cmd in content
        assert "/reset" not in content


class TestLsWorkspace:
    async def test_ls_workspace_no_service(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.ls_workspace()
        mock_ui.add_message.assert_called_with("agent", "_Not loaded yet._")

    async def test_ls_workspace_shows_panel(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        mock_service.get_workspace_files.return_value = ["a.csv", "b.csv"]
        await loaded_controller.ls_workspace()
        mock_ui.show_workspace_panel.assert_called_once_with(["a.csv", "b.csv"])

    async def test_ls_workspace_error_shows_message(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        mock_service.get_workspace_files.side_effect = RuntimeError("permission denied")
        await loaded_controller.ls_workspace()
        content = mock_ui.add_message.call_args[0][1]
        assert "permission denied" in content


# ---------------------------------------------------------------------------
# CLIController — choice handling
# ---------------------------------------------------------------------------


class TestChoiceHandling:
    async def test_show_choice_prompt_enters_awaiting_state(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller._show_choice_prompt("Pick one?", ["Alpha", "Beta"])
        assert controller._awaiting_choice is True
        assert controller._pending_choices == ["Alpha", "Beta"]
        mock_ui.add_input_class.assert_called_with("awaiting-choice")

    async def test_handle_user_choice_by_letter_resolves_to_text(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._pending_choices = ["yes", "no"]
        controller._awaiting_choice = True
        controller._other_choice_label = None
        result = await controller._handle_user_choice("A")
        assert result == "yes"

    async def test_handle_user_choice_freeform_text_sent_as_is(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._pending_choices = ["yes", "no"]
        controller._awaiting_choice = True
        controller._other_choice_label = None
        result = await controller._handle_user_choice("maybe later")
        assert result == "maybe later"

    async def test_handle_user_choice_other_label_prompts_custom_input(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._pending_choices = ["yes", "no"]
        controller._awaiting_choice = True
        controller._other_choice_label = "C"
        controller._awaiting_custom_choice_input = False
        await controller._handle_user_choice("C")
        assert controller._awaiting_custom_choice_input is True

    async def test_cancel_choice_exits_mode_and_returns_cancel(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._awaiting_choice = True
        controller._pending_choices = ["yes"]
        result = await controller.cancel_choice()
        assert controller._awaiting_choice is False
        assert result == "cancel"

    async def test_cancel_choice_no_op_when_not_awaiting(self, controller: CLIController) -> None:
        controller._awaiting_choice = False
        result = await controller.cancel_choice()
        assert result is None


# ---------------------------------------------------------------------------
# CLIController — run_agent streaming
# ---------------------------------------------------------------------------


async def _aiter(*events: AgentStreamEvent):
    for e in events:
        yield e


def _make_task_update(summary: str = "s", result: object = "done"):
    from opendatasci.tasks.base import (
        BackgroundTaskStatus,
        BackgroundTaskUpdate,
        BackgroundTaskUpdateKind,
    )

    task_id = uuid4()
    return BackgroundTaskUpdate(
        update_id=uuid4(),
        task_id=task_id,
        kind=BackgroundTaskUpdateKind.COMPLETED,
        summary=summary,
        status=BackgroundTaskStatus.COMPLETED,
        result=result,
    )


class TestBackgroundTaskWatcher:
    @staticmethod
    def _doorbell(*updates):
        from opendatasci.tasks.base import BackgroundTaskUpdateEvent

        async def _gen():
            for u in updates:
                yield BackgroundTaskUpdateEvent(task_id=u.task_id, update_id=u.update_id)

        return _gen()

    async def test_kicks_new_turn_when_idle(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        update = _make_task_update()
        mock_service.task_manager.listen_task_updates = MagicMock(
            return_value=self._doorbell(update)
        )
        mock_service.task_manager.pull_task_updates = AsyncMock(return_value=[update])
        mock_service.astream.return_value = _aiter()
        loaded_controller._agent_running = False

        await loaded_controller._watch_background_tasks()

        assert mock_service.astream.called
        # The watcher drains the task manager itself and hands the agent a
        # real TASK-origin batch — astream() is never called with nothing to
        # inject, since the agent no longer auto-drains at turn start.
        batch = mock_service.astream.call_args[0][0]
        assert len(batch) == 1
        assert batch[0].origin is MessageOrigin.TASK
        assert "done" in batch[0].content[0]["text"]

    async def test_no_chat_message_shown_for_raw_completion(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """The raw completion is never surfaced as a chat bubble — only the agent's own response is."""
        update = _make_task_update()
        mock_service.task_manager.listen_task_updates = MagicMock(
            return_value=self._doorbell(update)
        )
        mock_service.task_manager.pull_task_updates = AsyncMock(return_value=[update])
        mock_service.astream.return_value = _aiter()
        loaded_controller._agent_running = False

        await loaded_controller._watch_background_tasks()

        mock_ui.add_message.assert_not_called()

    async def test_no_new_turn_when_drain_finds_nothing(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """A race with another consumer (e.g. the mid-turn node) can leave the
        drain empty even after a completion notification — no turn should
        start over nothing to inject."""
        update = _make_task_update()
        mock_service.task_manager.listen_task_updates = MagicMock(
            return_value=self._doorbell(update)
        )
        mock_service.task_manager.pull_task_updates = AsyncMock(return_value=[])
        loaded_controller._agent_running = False

        await loaded_controller._watch_background_tasks()

        assert not mock_service.astream.called

    async def test_no_new_turn_when_turn_in_progress(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        update = _make_task_update()
        mock_service.task_manager.listen_task_updates = MagicMock(
            return_value=self._doorbell(update)
        )
        loaded_controller._agent_running = True

        await loaded_controller._watch_background_tasks()

        # Nothing is queued anymore — the running turn's own mid-turn node
        # (or the next turn's start) will pick the result up on its own.
        assert loaded_controller._pending_queue.is_empty()
        assert not mock_service.astream.called
        mock_ui.add_message.assert_not_called()

    async def test_no_new_turn_while_interrupted(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        update = _make_task_update()
        mock_service.task_manager.listen_task_updates = MagicMock(
            return_value=self._doorbell(update)
        )
        mock_service.is_user_input_required = AsyncMock(return_value=True)
        loaded_controller._agent_running = False

        await loaded_controller._watch_background_tasks()

        assert loaded_controller._pending_queue.is_empty()
        assert not mock_service.astream.called


class TestBackgroundTaskStatusPoll:
    async def test_running_tasks_shown_in_header(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        from opendatasci.tasks.base import BackgroundTaskRecord, BackgroundTaskStatus

        running = BackgroundTaskRecord(
            task_id=uuid4(), summary="crunching numbers", status=BackgroundTaskStatus.RUNNING
        )
        mock_service.task_manager = MagicMock()
        mock_service.task_manager.list_tasks = AsyncMock(return_value=[running])

        with patch("opendatasci._tui.controller._BACKGROUND_STATUS_POLL_SECONDS", 0):
            task = asyncio.create_task(loaded_controller._poll_background_task_status())
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        mock_ui.set_background_tasks.assert_any_call("crunching numbers")

    async def test_no_running_tasks_clears_header_once_something_was_shown(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        loaded_controller._last_background_status = "crunching numbers"  # previously shown
        mock_service.task_manager = MagicMock()
        mock_service.task_manager.list_tasks = AsyncMock(return_value=[])

        with patch("opendatasci._tui.controller._BACKGROUND_STATUS_POLL_SECONDS", 0):
            task = asyncio.create_task(loaded_controller._poll_background_task_status())
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        mock_ui.set_background_tasks.assert_any_call("")

    async def test_no_running_tasks_on_an_idle_session_never_touches_the_header(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """Nothing changed (idle session, nothing ever ran) — skip the redundant re-render."""
        mock_service.task_manager = MagicMock()
        mock_service.task_manager.list_tasks = AsyncMock(return_value=[])

        with patch("opendatasci._tui.controller._BACKGROUND_STATUS_POLL_SECONDS", 0):
            task = asyncio.create_task(loaded_controller._poll_background_task_status())
            await asyncio.sleep(0.01)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        mock_ui.set_background_tasks.assert_not_called()

    async def test_unchanged_running_tasks_only_render_once(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """The same running-task summary across multiple polls should not re-render each time."""
        from opendatasci.tasks.base import BackgroundTaskRecord, BackgroundTaskStatus

        running = BackgroundTaskRecord(
            task_id=uuid4(), summary="crunching numbers", status=BackgroundTaskStatus.RUNNING
        )
        mock_service.task_manager = MagicMock()
        mock_service.task_manager.list_tasks = AsyncMock(return_value=[running])

        with patch("opendatasci._tui.controller._BACKGROUND_STATUS_POLL_SECONDS", 0):
            task = asyncio.create_task(loaded_controller._poll_background_task_status())
            await asyncio.sleep(0.03)  # several poll iterations, same result each time
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        assert mock_ui.set_background_tasks.call_count == 1


class TestRunAgent:
    async def test_run_agent_no_service_shows_warning(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.run_agent("test")
        call = mock_ui.add_message.call_args
        assert "Still loading" in call[0][1]

    async def test_run_agent_token_event_opens_bubble(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        event = TokenEvent(content="Hello")
        mock_service.astream.return_value = _aiter(event)
        await loaded_controller.run_agent("hi")
        mock_ui.add_message.assert_any_call("agent", "")

    async def test_run_agent_response_event_adds_final_bubble(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        event = ResponseEvent(content="Final answer")
        mock_service.astream.return_value = _aiter(event)
        await loaded_controller.run_agent("query")
        mock_ui.add_message.assert_any_call("agent", "Final answer")

    async def test_run_agent_error_event_appends_error(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        event = ErrorEvent(content="something went wrong")
        mock_service.astream.return_value = _aiter(event)
        await loaded_controller.run_agent("query")
        call = mock_ui.add_message.call_args
        assert call[0][0] == "error"
        assert "something went wrong" in call[0][1]

    async def test_run_agent_exception_sets_error_content(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        async def _raise():
            raise RuntimeError("boom")
            yield  # make it a generator

        mock_service.astream.return_value = _raise()
        await loaded_controller.run_agent("query")
        call = mock_ui.add_message.call_args
        assert call[0][0] == "error"
        assert "boom" in call[0][1]

    async def test_run_agent_resets_agent_running_flag_on_finish(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        mock_service.astream.return_value = _aiter()
        await loaded_controller.run_agent("q")
        assert loaded_controller._agent_running is False

    async def test_run_agent_stops_turn_status_bar_on_finish(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        bar = mock_ui.add_turn_status_bar.return_value
        loaded_controller._active_turn_status = bar
        mock_service.astream.return_value = _aiter()
        await loaded_controller.run_agent("q")
        bar.stop.assert_called()

    async def test_run_agent_usage_event_updates_context(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        bar = mock_ui.add_turn_status_bar.return_value
        loaded_controller._active_turn_status = bar
        event = UsageEvent(input_tokens=1200, output_tokens=300, cache_read_tokens=600)
        mock_service.astream.return_value = _aiter(event)
        await loaded_controller.run_agent("q")
        bar.update_context.assert_called_once_with(1500, 600)

    async def test_run_agent_tool_call_creates_ephemeral(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        loaded_controller._show_tool_calls = True
        event = ToolCallEvent(tool="execute", tool_call_id="tc1", summary="sum")
        mock_service.astream.return_value = _aiter(event)
        await loaded_controller.run_agent("q")
        mock_ui.add_ephemeral_block.assert_called()

    async def test_run_agent_tool_result_marks_ephemeral_done(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        loaded_controller._show_tool_calls = True
        eph = mock_ui.add_ephemeral_block.return_value
        events = [
            ToolCallEvent(tool="execute", tool_call_id="tc1"),
            ToolResultEvent(tool_call_id="tc1"),
        ]
        mock_service.astream.return_value = _aiter(*events)
        await loaded_controller.run_agent("q")
        eph.set_done.assert_called()

    async def test_run_agent_reasoning_event_creates_thinking_bubble(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        event = ReasoningEvent(content="thinking…")
        mock_service.astream.return_value = _aiter(event)
        await loaded_controller.run_agent("q")
        mock_ui.add_thinking_block.assert_called()

    async def test_run_agent_does_not_add_a_divider_at_end(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """No line between turns — the user/agent bubbles alone separate them."""
        mock_service.astream.return_value = _aiter()
        await loaded_controller.run_agent("q")
        mock_ui.add_divider.assert_not_called()

    async def test_run_agent_task_block_marked_done_on_tool_result(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """Worker block turns green (set_done) when task tool_result arrives."""
        wb = mock_ui.add_task_block.return_value
        events = [
            ToolCallEvent(tool="task", tool_call_id="sw1", task_summaries=["Task A", "Task B"]),
            TaskDoneEvent(task_idx=0, success=True),
            TaskDoneEvent(task_idx=1, success=True),
            ToolResultEvent(content="done", tool_call_id="sw1"),
        ]
        mock_service.astream.return_value = _aiter(*events)
        await loaded_controller.run_agent("q")
        wb.set_done.assert_called()

    async def test_run_agent_task_task_done_updates_block(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """Each task_done event calls mark_task_done on the worker block."""
        wb = mock_ui.add_task_block.return_value
        events = [
            ToolCallEvent(tool="task", tool_call_id="sw1", task_summaries=["Task A", "Task B"]),
            TaskDoneEvent(task_idx=0, success=True),
            TaskDoneEvent(task_idx=1, success=True),
            ToolResultEvent(content="done", tool_call_id="sw1"),
        ]
        mock_service.astream.return_value = _aiter(*events)
        await loaded_controller.run_agent("q")
        wb.mark_task_done.assert_any_call(0)
        wb.mark_task_done.assert_any_call(1)

    async def test_run_agent_task_task_done_not_lost_when_parallel_tool_result_fires_first(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """Regression: when a parallel tool's tool_result fires before task_done events,
        the worker block must still receive mark_task_done for each completing worker.

        Without the fix, the tool_result handler reset _task_block to None, causing
        subsequent task_done events to be silently dropped — leaving the block blue.
        """
        wb = mock_ui.add_task_block.return_value
        # Simulate: Tool A and task called in parallel.
        # Tool A's tool_result arrives BEFORE the task_done events (Tool A was faster).
        events = [
            ToolCallEvent(tool="execute", tool_call_id="tc_a"),
            ToolCallEvent(tool="task", tool_call_id="sw1", task_summaries=["Task A", "Task B"]),
            # Tool A finishes first — its tool_result arrives before task_done
            ToolResultEvent(content="result", tool_call_id="tc_a"),
            # Workers complete after Tool A's result
            TaskDoneEvent(task_idx=0, success=True),
            TaskDoneEvent(task_idx=1, success=True),
            ToolResultEvent(content="done", tool_call_id="sw1"),
        ]
        mock_service.astream.return_value = _aiter(*events)
        await loaded_controller.run_agent("q")
        # Both workers must be individually marked done despite Tool A's result firing first
        wb.mark_task_done.assert_any_call(0)
        wb.mark_task_done.assert_any_call(1)
        # And the block itself must be set done
        wb.set_done.assert_called()


# ---------------------------------------------------------------------------
# CLIController — resume_with_input / resume_with_approval
# ---------------------------------------------------------------------------


class TestResumeMethods:
    async def test_resume_with_input_calls_service_resume_not_astream(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        await loaded_controller.resume_with_input("blue")
        mock_service.resume_with_input.assert_called_once_with("blue")
        mock_service.astream.assert_not_called()

    async def test_resume_with_approval_calls_service_resume_not_astream(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        await loaded_controller.resume_with_approval(True)
        mock_service.resume_with_approval.assert_called_once_with(True)
        mock_service.astream.assert_not_called()

    async def test_resume_with_input_no_service_shows_warning(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.resume_with_input("blue")
        call = mock_ui.add_message.call_args
        assert "Still loading" in call[0][1]

    async def test_resume_with_input_drains_pending_queue_afterward(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        loaded_controller._enqueue_pending("queued query", "queued display")
        mock_service.resume_with_input.return_value = _aiter()
        mock_service.astream.return_value = _aiter()
        await loaded_controller.resume_with_input("blue")
        mock_service.astream.assert_called_once()

    async def test_resume_with_approval_resets_awaiting_flag(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        loaded_controller._awaiting_approval = True
        await loaded_controller.resume_with_approval(False)
        assert loaded_controller.awaiting_approval is False

    async def test_drain_loop_triggers_empty_turn_for_undrained_task_updates(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        """A task result missed by the mid-turn node still gets surfaced right after the turn."""
        update = _make_task_update()
        mock_service.astream.return_value = _aiter()
        mock_service.task_manager.has_task_updates = MagicMock(side_effect=[True, False])
        mock_service.task_manager.pull_task_updates = AsyncMock(return_value=[update])

        await loaded_controller.run_agent("query")

        assert mock_service.astream.call_count == 2
        batch = mock_service.astream.call_args_list[-1][0][0]
        assert len(batch) == 1
        assert batch[0].origin is MessageOrigin.TASK

    async def test_drain_loop_stops_while_interrupted_even_with_task_updates(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        mock_service.astream.return_value = _aiter()
        mock_service.is_user_input_required = AsyncMock(return_value=True)
        mock_service.task_manager.has_task_updates = MagicMock(return_value=True)

        await loaded_controller.run_agent("query")

        mock_service.astream.assert_called_once()


# ---------------------------------------------------------------------------
# CLIController — stop_agent
# ---------------------------------------------------------------------------


class TestStopAgent:
    async def test_stop_agent_not_running_shows_info_message(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._agent_running = False
        await controller.stop_agent()
        content = mock_ui.add_message.call_args[0][1]
        assert "No agent is currently running" in content

    async def test_stop_agent_not_running_does_not_call_ui_stop(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._agent_running = False
        await controller.stop_agent()
        mock_ui.stop_agent.assert_not_called()

    async def test_stop_agent_when_running_calls_ui_stop(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        loaded_controller._agent_running = True
        await loaded_controller.stop_agent()
        mock_ui.stop_agent.assert_called_once()

    async def test_stop_agent_when_running_rolls_back_turn(
        self, loaded_controller: CLIController, mock_service: MagicMock, mock_ui: MagicMock
    ) -> None:
        loaded_controller._agent_running = True
        await loaded_controller.stop_agent()
        mock_service.rewind_turn.assert_awaited_once()

    async def test_stop_agent_when_running_shows_stopped_message(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        loaded_controller._agent_running = True
        await loaded_controller.stop_agent()
        contents = [c[0][1] for c in mock_ui.add_message.call_args_list]
        assert any("stopped" in c.lower() for c in contents)

    async def test_stop_agent_no_service_still_cancels_ui(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._agent_running = True
        controller._service = None
        await controller.stop_agent()
        mock_ui.stop_agent.assert_called_once()

    @staticmethod
    def _hang(mock_service: MagicMock) -> tuple[asyncio.Event, list[str]]:
        """Make the agent's turn hang; returns its start event and a log of what happens."""
        started, log = asyncio.Event(), []

        async def astream(*_):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)  # e.g. killing a subprocess
                log.append("turn ended")
            yield

        async def rewind() -> None:
            log.append("rewound")

        mock_service.astream.side_effect = astream
        mock_service.rewind_turn.side_effect = rewind
        return started, log

    async def test_rewinds_only_once_the_turn_has_ended(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        started, log = self._hang(mock_service)
        turn = asyncio.create_task(loaded_controller.run_agent("hi"))
        await started.wait()

        await loaded_controller.stop_agent()

        assert log == ["turn ended", "rewound"]
        assert turn.cancelled()
        assert not loaded_controller.agent_running

    async def test_stops_a_turn_the_app_started_and_keeps_its_watcher(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        started, log = self._hang(mock_service)
        watcher = asyncio.create_task(
            loaded_controller._run_unprompted_turn([Invocation.from_text("task done")])
        )
        await started.wait()

        await loaded_controller.stop_agent()
        await watcher  # returns instead of being cancelled with the turn

        assert log == ["turn ended", "rewound"]
        assert not loaded_controller.agent_running

    async def test_cancelling_the_watcher_ends_its_turn(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        started, log = self._hang(mock_service)
        watcher = asyncio.create_task(
            loaded_controller._run_unprompted_turn([Invocation.from_text("task done")])
        )
        await started.wait()

        watcher.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watcher

        assert log == ["turn ended"]


# ---------------------------------------------------------------------------
# CLIController — lifecycle
# ---------------------------------------------------------------------------


class TestLifecycle:
    async def test_close_no_service_is_noop(self, controller: CLIController) -> None:
        await controller.close()  # should not raise

    async def test_close_closes_the_agent(self, loaded_controller: CLIController) -> None:
        close_agent = AsyncMock()
        loaded_controller._exit_stack.push_async_callback(close_agent)
        await loaded_controller.close()
        close_agent.assert_awaited_once()

    def test_awaiting_choice_property(self, controller: CLIController) -> None:
        assert controller.awaiting_choice is False
        controller._awaiting_choice = True
        assert controller.awaiting_choice is True


# ---------------------------------------------------------------------------
# CLIController — session ID
# ---------------------------------------------------------------------------


class TestSessionId:
    def test_session_id_stored_on_controller(self) -> None:
        ui = MagicMock()
        ctrl = CLIController(
            ui=ui,
            workspace_path="/fake/data.csv",
            datasci_config=OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5"),
            session_id="deadbeef",
        )
        assert ctrl._session_id == "deadbeef"

    async def test_boot_wires_agent_from_create_agent_into_service(
        self, mock_ui: MagicMock
    ) -> None:
        # boot() now delegates agent construction (including the session context
        # store) to create_desktop_agent(), enters it as an async context manager, and
        # wraps the agent in the TUI service.
        ctrl = CLIController(
            ui=mock_ui,
            workspace_path="/fake/data.csv",
            datasci_config=OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5"),
            session_id="cafebabe",
        )

        mock_workspace = MagicMock()
        mock_workspace.get_reference.return_value = "/tmp/fake_workspace"
        # The agent acts as its own async context manager.
        mock_agent = MagicMock()
        mock_agent.__aenter__ = AsyncMock(return_value=mock_agent)
        mock_agent.__aexit__ = AsyncMock(return_value=None)
        mock_agent.workspace = mock_workspace
        mock_create_agent = MagicMock(return_value=mock_agent)
        mock_service_instance = MagicMock()
        mock_service_cls = MagicMock(return_value=mock_service_instance)
        fake_info = MagicMock(
            is_directory=False, workspaces=[{"name": "data.csv"}], workspace_count=1
        )

        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch("opendatasci._tui.controller.create_desktop_agent", mock_create_agent),
            patch("opendatasci._tui.controller.OpenDataSciTuiService", mock_service_cls),
            patch("opendatasci._tui.session.CLISessionInfo.from_path", return_value=fake_info),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
        ):
            await ctrl.boot()

        # create_desktop_agent was invoked for the workspace, and the resulting agent
        # was handed to the service.
        mock_create_agent.assert_called_once()
        assert mock_create_agent.call_args.kwargs["session_id"] == "cafebabe"
        _, svc_kwargs = mock_service_cls.call_args
        assert svc_kwargs["agent"] is mock_agent
        assert ctrl._service is mock_service_instance
        # Paths in the agent's messages are resolved against the workspace.
        mock_ui.set_workspace_root.assert_called_once_with(Path("/tmp/fake_workspace"))


# ---------------------------------------------------------------------------
# CLIController — boot failure messages
# ---------------------------------------------------------------------------

_BOOT_PATCHES = (
    "opendatasci._tui.controller.load_global_mcp_servers",
    "pathlib.Path.resolve",
    "pathlib.Path.is_dir",
)


def _make_boot_ctrl(mock_ui: MagicMock, workspace_path: str = "/fake/data.csv") -> CLIController:
    return CLIController(
        ui=mock_ui,
        workspace_path=workspace_path,
        datasci_config=OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5"),
        session_id="testsid0",
    )


class TestBootFailures:
    async def test_file_not_found_shows_tailored_message(self, mock_ui: MagicMock) -> None:
        ctrl = _make_boot_ctrl(mock_ui)
        with (
            patch("pathlib.Path.is_file", return_value=False),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent", side_effect=FileNotFoundError()
            ),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path"),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
            patch("opendatasci._tui.controller.CLIController._did_you_mean", return_value=""),
        ):
            await ctrl.boot()

        content = mock_ui.add_message.return_value.set_content.call_args[0][0]
        assert "File not found" in content
        assert "/fake/data.csv" in content
        assert "Check the path" in content

    async def test_file_not_found_includes_did_you_mean_when_close_match_exists(
        self, mock_ui: MagicMock, tmp_path: Path
    ) -> None:
        existing = tmp_path / "data.csv"
        existing.touch()
        typo = str(tmp_path / "daata.csv")
        ctrl = _make_boot_ctrl(mock_ui, workspace_path=typo)

        with (
            patch("pathlib.Path.is_file", return_value=False),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent", side_effect=FileNotFoundError()
            ),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path"),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path(typo)),
        ):
            await ctrl.boot()

        content = mock_ui.add_message.return_value.set_content.call_args[0][0]
        assert "Did you mean" in content
        assert "data.csv" in content

    async def test_file_not_found_no_hint_when_no_close_match(
        self, mock_ui: MagicMock, tmp_path: Path
    ) -> None:
        (tmp_path / "completely_different.csv").touch()
        typo = str(tmp_path / "xyz.csv")
        ctrl = _make_boot_ctrl(mock_ui, workspace_path=typo)

        with (
            patch("pathlib.Path.is_file", return_value=False),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent", side_effect=FileNotFoundError()
            ),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path"),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path(typo)),
        ):
            await ctrl.boot()

        content = mock_ui.add_message.return_value.set_content.call_args[0][0]
        assert "Did you mean" not in content

    async def test_permission_error_shows_tailored_message(self, mock_ui: MagicMock) -> None:
        ctrl = _make_boot_ctrl(mock_ui)
        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent", side_effect=PermissionError()
            ),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path"),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
        ):
            await ctrl.boot()

        content = mock_ui.add_message.return_value.set_content.call_args[0][0]
        assert "Permission denied" in content
        assert "/fake/data.csv" in content

    async def test_llm_provider_error_shows_api_key_guidance(self, mock_ui: MagicMock) -> None:

        ctrl = _make_boot_ctrl(mock_ui)
        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent",
                side_effect=ValueError("bad key"),
            ),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path"),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
        ):
            await ctrl.boot()

        content = mock_ui.add_message.return_value.set_content.call_args[0][0]
        assert "Provider error" in content
        assert "bad key" in content

    async def test_generic_exception_falls_through_to_default_message(
        self, mock_ui: MagicMock
    ) -> None:
        ctrl = _make_boot_ctrl(mock_ui)
        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent",
                side_effect=RuntimeError("something unexpected"),
            ),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path"),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
        ):
            await ctrl.boot()

        content = mock_ui.add_message.return_value.set_content.call_args[0][0]
        assert "Failed to load" in content


# ---------------------------------------------------------------------------
# _did_you_mean — sibling lookup edge cases
# ---------------------------------------------------------------------------


class TestDidYouMean:
    def test_close_sibling_produces_hint(self, tmp_path: Path) -> None:
        (tmp_path / "data.csv").write_text("")
        hint = CLIController._did_you_mean(str(tmp_path / "dato.csv"))
        assert "Did you mean" in hint
        assert "data.csv" in hint

    def test_no_close_match_returns_empty_string(self, tmp_path: Path) -> None:
        (tmp_path / "z.csv").write_text("")
        assert CLIController._did_you_mean(str(tmp_path / "completely_different.txt")) == ""

    def test_oserror_on_iterdir_returns_empty_string(self) -> None:
        """If the parent directory can't be listed (e.g. permission denied) the
        hint must degrade gracefully to an empty string — not propagate the error."""
        with patch("pathlib.Path.iterdir", side_effect=OSError("denied")):
            assert CLIController._did_you_mean("/something/missing.csv") == ""


# ---------------------------------------------------------------------------
# _describe_data — data summary lines
# ---------------------------------------------------------------------------


class TestDescribeData:
    def test_directory_pluralises_count(self) -> None:
        info = MagicMock(is_directory=True, workspace_count=3)
        assert CLIController._describe_data(info) == "3 files"

    def test_directory_singular_count(self) -> None:
        info = MagicMock(is_directory=True, workspace_count=1)
        assert CLIController._describe_data(info) == "1 file"

    def test_single_file_returns_empty(self) -> None:
        info = MagicMock(is_directory=False)
        assert CLIController._describe_data(info) == ""


# ---------------------------------------------------------------------------
# run_agent — unexpected event-type warning path
# ---------------------------------------------------------------------------


class TestRunAgentSkipsNonStreamEvent:
    async def test_warns_and_skips_non_stream_event(
        self,
        loaded_controller: CLIController,
        mock_service: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """If astream() yields something that isn't a AgentStreamEvent (e.g. a stray
        dict from a misbehaving service), the controller must log a warning and
        continue — never crash, never dispatch."""
        import logging

        async def mixed_stream():
            yield {"this": "should-be-skipped"}  # not a AgentStreamEvent
            yield ResponseEvent(content="final")

        mock_service.astream = MagicMock(return_value=mixed_stream())
        with caplog.at_level(logging.WARNING, logger="opendatasci._tui.controller"):
            await loaded_controller.run_agent("q")
        assert any("unexpected type" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Slash-command dispatch — branches not exercised in TestOnSubmit
# ---------------------------------------------------------------------------


class TestSlashDispatch:
    async def test_slash_compact_invokes_compact(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        await loaded_controller.on_submit("/compact")
        mock_service.compact_chat_history.assert_awaited()

    async def test_slash_ls_workspace_invokes_workspace_listing(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        await loaded_controller.on_submit("/ls-workspace")
        mock_service.get_workspace_files.assert_called()

    async def test_slash_models_opens_config_panel_at_models_node(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await loaded_controller.on_submit("/models")
        mock_ui.open_config_panel.assert_called_once()
        assert mock_ui.open_config_panel.call_args[0][2] == ["models"]

    async def test_slash_config_opens_config_panel_at_root(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await loaded_controller.on_submit("/config")
        mock_ui.open_config_panel.assert_called_once()
        assert mock_ui.open_config_panel.call_args[0][2] == []

    async def test_slash_settings_opens_config_panel_at_root(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await loaded_controller.on_submit("/settings")
        mock_ui.open_config_panel.assert_called_once()
        assert mock_ui.open_config_panel.call_args[0][2] == []

    async def test_slash_help_renders_help(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await loaded_controller.on_submit("/help")
        rendered = " ".join(str(c.args[1]) for c in mock_ui.add_message.call_args_list)
        assert "/help" in rendered or "command" in rendered.lower()

    async def test_slash_vars_shows_deprecation_message(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        """``/vars`` was removed; the controller now responds with a deprecation hint."""
        await loaded_controller.on_submit("/vars")
        last_message = mock_ui.add_message.call_args.args[1]
        assert "/vars" in last_message
        assert "removed" in last_message


# ---------------------------------------------------------------------------
# compact — error branch must stop the timer
# ---------------------------------------------------------------------------


class TestCompactStopsTimer:
    async def test_compact_failure_stops_turn_status_bar(
        self, loaded_controller: CLIController, mock_ui: MagicMock, mock_service: MagicMock
    ) -> None:
        """When compact_chat_history raises, the inline turn-status timer must be
        stopped so the UI does not leak a ticking counter on a finished turn."""
        timer = mock_ui.add_turn_status_bar.return_value
        mock_service.compact_chat_history = AsyncMock(side_effect=RuntimeError("boom"))
        await loaded_controller.compact()
        timer.stop.assert_called()


# ---------------------------------------------------------------------------
# Slash commands with trailing text (2.1.3)
# ---------------------------------------------------------------------------


class TestSlashCommandArguments:
    """_handle_slash matches only the head token, so trailing text is tolerated."""

    async def test_help_with_trailing_text_still_runs_help(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        action, _ = await controller.on_submit("/help me please")
        assert action == ""
        content = mock_ui.add_message.call_args[0][1]
        assert "Unknown command" not in content

    async def test_exit_with_trailing_text_quits(self, controller: CLIController) -> None:
        action, _ = await controller.on_submit("/exit now")
        assert action == "quit"

    async def test_models_with_trailing_text_dispatches(
        self, loaded_controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await loaded_controller.on_submit("/models verbose")
        mock_ui.open_config_panel.assert_called_once()

    async def test_unknown_command_with_args_reports_head_token(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.on_submit("/bogus arg1 arg2")
        content = mock_ui.add_message.call_args[0][1]
        assert "Unknown command" in content
        assert "/bogus" in content

    async def test_awaiting_choice_exit_with_trailing_text_quits(
        self, controller: CLIController
    ) -> None:
        await controller._show_choice_prompt("Pick one", ["a", "b"])
        action, _ = await controller.on_submit("/exit now")
        assert action == "quit"


# ---------------------------------------------------------------------------
# Boot-failure dead state (2.1.5)
# ---------------------------------------------------------------------------


class TestBootFailedState:
    def test_boot_failed_false_initially(self, controller: CLIController) -> None:
        assert controller._boot_failed is False

    async def test_boot_failure_sets_flag(self, mock_ui: MagicMock) -> None:
        ctrl = _make_boot_ctrl(mock_ui)
        with (
            patch("pathlib.Path.is_file", return_value=False),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent", side_effect=FileNotFoundError()
            ),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path"),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
            patch("opendatasci._tui.controller.CLIController._did_you_mean", return_value=""),
        ):
            await ctrl.boot()

        assert ctrl._boot_failed is True

    async def test_run_agent_after_boot_failure_explains_dead_state(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._boot_failed = True

        await controller.run_agent("analyse this")

        content = mock_ui.add_message.call_args[0][1]
        assert "Startup failed" in content
        assert "Still loading" not in content
        assert "/exit" in content

    async def test_run_agent_while_still_loading_keeps_wait_message(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        await controller.run_agent("analyse this")

        content = mock_ui.add_message.call_args[0][1]
        assert "Still loading" in content


# ---------------------------------------------------------------------------
# Controller state properties used by app-level stop shortcuts (2.1.4)
# ---------------------------------------------------------------------------


class TestControllerStateProperties:
    def test_agent_running_false_initially(self, controller: CLIController) -> None:
        assert controller.agent_running is False

    def test_agent_running_reflects_internal_flag(self, controller: CLIController) -> None:
        controller._agent_running = True
        assert controller.agent_running is True

    def test_has_paste_attachment_false_initially(self, controller: CLIController) -> None:
        assert controller.has_paste_attachment is False

    def test_has_paste_attachment_tracks_paste_lifecycle(self, controller: CLIController) -> None:
        controller.on_paste("line1\nline2")
        assert controller.has_paste_attachment is True
        controller.clear_paste_attachment()
        assert controller.has_paste_attachment is False


# ---------------------------------------------------------------------------
# CLIController.open_config_panel / _apply_config_changes — /config,
# /settings, /models
# ---------------------------------------------------------------------------


class TestOpenConfigPanel:
    def test_builds_tree_and_opens_at_root_by_default(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.open_config_panel()
        mock_ui.open_config_panel.assert_called_once()
        root, values, start_path, on_apply, _initial_mcp_servers = (
            mock_ui.open_config_panel.call_args[0]
        )
        assert root.key == "root"
        assert start_path == []
        assert on_apply == controller._apply_config_changes

    def test_jumps_to_the_requested_start_path(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.open_config_panel(["models"])
        start_path = mock_ui.open_config_panel.call_args[0][2]
        assert start_path == ["models"]

    def test_initial_values_reflect_the_active_config_and_theme(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        _theme.active_name = "light"
        try:
            controller.open_config_panel()
        finally:
            _theme.active_name = "dark (colorblind)"
        values = mock_ui.open_config_panel.call_args[0][1]
        assert values["theme"] == "light"
        assert values["provider"] == "anthropic"
        assert values["model"] == "claude-sonnet-5-5"

    def test_uses_booted_cfg_over_base_config_once_available(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._cfg = OpenDataSciConfig(provider="openai", model="gpt-6.2-sol")
        controller.open_config_panel()
        values = mock_ui.open_config_panel.call_args[0][1]
        assert values["provider"] == "openai"
        assert values["model"] == "gpt-6.2-sol"


class TestApplyConfigChangesTheme:
    async def test_theme_change_updates_active_name_and_refreshes_ui(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        try:
            with patch("opendatasci._tui.controller.save_settings_values"):
                error = await controller._apply_config_changes({"theme": "light"})
            assert error is None
            assert _theme.active_name == "light"
            mock_ui.refresh_theme.assert_called_once()
        finally:
            _theme.active_name = "dark (colorblind)"

    async def test_theme_only_change_does_not_touch_the_agent(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        try:
            with patch("opendatasci._tui.controller.save_settings_values"):
                await controller._apply_config_changes({"theme": "light"})
        finally:
            _theme.active_name = "dark (colorblind)"
        assert controller._service is None  # never rebuilt


class TestShowToolCalls:
    async def _presenter_flag(self, controller: CLIController) -> bool:
        with patch("opendatasci._tui.controller._TurnPresenter") as presenter_cls:
            presenter_cls.return_value.cleanup = AsyncMock()
            await controller._run_turn(_aiter())
        return presenter_cls.call_args.kwargs["show_tool_calls"]

    async def test_tool_calls_are_hidden_by_default(self, controller: CLIController) -> None:
        assert await self._presenter_flag(controller) is False

    def test_config_panel_shows_the_current_choice(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller.open_config_panel()
        assert mock_ui.open_config_panel.call_args[0][1]["show_tool_calls"] == "off"

    async def test_turning_them_on_applies_to_the_next_turn_and_is_saved(
        self, controller: CLIController
    ) -> None:
        with patch("opendatasci._tui.controller.save_settings_values") as save:
            error = await controller._apply_config_changes({"show_tool_calls": "on"})
        assert error is None
        save.assert_called_once_with({"show_tool_calls": True})
        assert await self._presenter_flag(controller) is True
        assert controller._service is None  # the agent is not rebuilt


class TestToolToggles:
    def test_config_panel_lists_the_agents_tools_with_their_state(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._service = MagicMock(
            builtin_tools={"execute": "Run code.", "grep": "Search.", "ls": "List."}
        )
        controller._cfg = OpenDataSciConfig(disabled_tools=["grep"], enabled_tools=["ls"])
        controller.open_config_panel()
        root, values = mock_ui.open_config_panel.call_args[0][:2]
        tools = next(n for n in root.children if n.key == "tools")
        assert [(n.label, n.description) for n in tools.children] == [
            ("execute", "Run code."),
            ("grep", "Search."),
            ("ls", "List."),
        ]
        assert (values["tool:execute"], values["tool:grep"], values["tool:ls"]) == (
            "default",
            "off",
            "on",
        )

    async def test_tool_states_rebuild_the_agent_and_are_saved(
        self, controller: CLIController
    ) -> None:
        controller._base_config = OpenDataSciConfig(
            disabled_tools=["grep", "ls"], enabled_tools=["read_file"]
        )
        with (
            patch.object(controller, "_rebuild_agent", AsyncMock(return_value=None)) as rebuild,
            patch("opendatasci._tui.controller.save_settings_values") as save,
        ):
            error = await controller._apply_config_changes(
                {"tool:execute": "off", "tool:grep": "on", "tool:read_file": "default"}
            )
        assert error is None
        new_cfg = rebuild.call_args[0][0]
        assert (new_cfg.disabled_tools, new_cfg.enabled_tools) == (["execute", "ls"], ["grep"])
        save.assert_called_once_with(
            {"disabled_tools": ["execute", "ls"], "enabled_tools": ["grep"]}
        )


class TestApplyConfigChangesModelProvider:
    async def test_empty_changes_are_a_noop(self, controller: CLIController) -> None:
        assert await controller._apply_config_changes({}) is None

    async def test_agent_running_blocks_the_change(self, controller: CLIController) -> None:
        controller._agent_running = True
        error = await controller._apply_config_changes({"model": "claude-opus-5-5"})
        assert error is not None
        assert "running" in error.lower()

    async def test_unknown_provider_is_rejected(self, controller: CLIController) -> None:
        error = await controller._apply_config_changes({"provider": "not-a-real-provider"})
        assert error is not None
        assert "Invalid value for provider" in error
        assert controller._service is None

    async def test_missing_api_key_is_reported_without_rebuilding(
        self, controller: CLIController
    ) -> None:
        # base_config has no openai_api_key set.
        error = await controller._apply_config_changes(
            {"provider": "openai", "model": "gpt-6.2-sol"}
        )
        assert error is not None
        assert "OpenAI" in error
        assert controller._service is None

    async def test_azure_service_principal_needs_no_api_key(
        self, controller: CLIController, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET"):
            monkeypatch.setenv(name, "x")
        with patch.object(controller, "_rebuild_agent", AsyncMock(return_value="stop")) as rebuild:
            assert await controller._apply_config_changes({"provider": "azure"}) == "stop"
        rebuild.assert_awaited_once()

    async def test_a_local_server_needs_no_api_key(self, controller: CLIController) -> None:
        with patch.object(controller, "_rebuild_agent", AsyncMock(return_value="stop")) as rebuild:
            changes = {"provider": "openai_compatible_server"}
            assert await controller._apply_config_changes(changes) == "stop"
        rebuild.assert_awaited_once()

    async def test_successful_rebuild_swaps_in_new_config(
        self, controller: CLIController, mock_ui: MagicMock
    ) -> None:
        controller._cfg = OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5")
        controller._service = MagicMock()
        close_old_agent = AsyncMock()
        controller._exit_stack.push_async_callback(close_old_agent)

        fake_agent = MagicMock()
        fake_agent.workspace.get_reference.return_value = "/fake/data.csv"

        @asynccontextmanager
        async def _fake_create_agent(*args, **kwargs):
            yield fake_agent

        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent", side_effect=_fake_create_agent
            ),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.controller.save_settings_values") as mock_save_settings,
        ):
            error = await controller._apply_config_changes({"model": "claude-opus-5-5"})

        assert error is None
        assert controller._base_config.model == "claude-opus-5-5"
        close_old_agent.assert_awaited_once()
        await controller.close()
        mock_save_settings.assert_called_once_with({"model": "claude-opus-5-5"})

    async def test_failed_rebuild_keeps_old_service_and_reports_error(
        self, controller: CLIController
    ) -> None:
        controller._cfg = OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5")
        old_service = MagicMock()
        controller._service = old_service
        close_old_agent = AsyncMock()
        controller._exit_stack.push_async_callback(close_old_agent)

        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent",
                side_effect=RuntimeError("boom"),
            ),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
        ):
            error = await controller._apply_config_changes({"model": "claude-opus-5-5"})

        assert error is not None
        assert "boom" in error
        assert controller._service is old_service
        close_old_agent.assert_not_awaited()


class TestApplyConfigChangesExtendedFields:
    """Credentials, limits, and folders set through /config."""

    @pytest.fixture
    def rebuild_ok(self, controller: CLIController):
        fake_agent = MagicMock()
        fake_agent.workspace.get_reference.return_value = "/fake/data.csv"
        created: list[OpenDataSciConfig] = []
        self.session_ids: list[str] = []

        @asynccontextmanager
        async def _fake_create_agent(*args, config, session_id, **kwargs):
            created.append(config)
            self.session_ids.append(session_id)
            yield fake_agent

        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch(
                "opendatasci._tui.controller.create_desktop_agent", side_effect=_fake_create_agent
            ),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.controller.save_settings_values") as save_settings,
            patch("opendatasci._tui.controller.save_secret_values") as save_secrets,
        ):
            yield created, save_settings, save_secrets

    async def test_the_conversation_carries_on(self, controller: CLIController, rebuild_ok) -> None:
        # The new agent is of the same session, so it finds the conversation on screen.
        await controller._apply_config_changes({"desktop_code_exec_timeout": "600"})
        assert self.session_ids == ["testsid0"]

    async def test_credentials_go_to_the_secrets_store(
        self, controller: CLIController, rebuild_ok
    ) -> None:
        created, save_settings, save_secrets = rebuild_ok
        error = await controller._apply_config_changes(
            {"anthropic_api_key": "sk-new", "azure_endpoint": "https://r.openai.azure.com"}
        )
        assert error is None
        assert created[-1].anthropic_api_key.get_secret_value() == "sk-new"
        save_secrets.assert_called_once_with(
            {"anthropic_api_key": "sk-new", "azure_endpoint": "https://r.openai.azure.com"}
        )
        save_settings.assert_not_called()

    async def test_key_staged_with_provider_switch_is_accepted(
        self, controller: CLIController, rebuild_ok
    ) -> None:
        created, _, save_secrets = rebuild_ok
        error = await controller._apply_config_changes(
            {"provider": "openai", "model": "gpt-6.2-sol", "openai_api_key": "sk-openai"}
        )
        assert error is None
        assert created[-1].provider == "openai"
        save_secrets.assert_called_once_with({"openai_api_key": "sk-openai"})

    async def test_limits_are_coerced_and_persisted_as_settings(
        self, controller: CLIController, rebuild_ok
    ) -> None:
        created, save_settings, save_secrets = rebuild_ok
        error = await controller._apply_config_changes(
            {"autocompaction_threshold": "64000", "desktop_code_exec_timeout": "600"}
        )
        assert error is None
        assert created[-1].autocompaction_threshold == 64000
        assert created[-1].desktop.code_exec_timeout == 600
        save_settings.assert_called_once_with(
            {"autocompaction_threshold": "64000", "desktop_code_exec_timeout": "600"}
        )
        save_secrets.assert_not_called()

    async def test_cleared_optional_value_becomes_none(
        self, controller: CLIController, rebuild_ok
    ) -> None:
        created, _, _ = rebuild_ok
        assert await controller._apply_config_changes({"llm_server_base_url": ""}) is None
        assert created[-1].llm_server_base_url is None

    async def test_skill_folders_apply_to_the_session_only(
        self, controller: CLIController, rebuild_ok
    ) -> None:
        created, save_settings, save_secrets = rebuild_ok
        error = await controller._apply_config_changes({"skills_directory": "/s"})
        assert error is None
        assert created[-1].skills_directory == Path("/s")
        save_settings.assert_not_called()
        save_secrets.assert_not_called()

    async def test_invalid_number_is_rejected_without_rebuilding(
        self, controller: CLIController
    ) -> None:
        error = await controller._apply_config_changes({"autocompaction_threshold": "lots"})
        assert error is not None
        assert "autocompaction_threshold" in error
        assert controller._service is None


class TestUpdatedConfig:
    def test_an_invalid_value_is_dropped_and_the_others_kept(self) -> None:
        from opendatasci._tui.controller import updated_config

        config, error = updated_config(
            OpenDataSciConfig(), {"provider": "nope", "name": "Ada", "autocompaction_threshold": -1}
        )
        assert (config.provider, config.name) == ("anthropic", "Ada")
        assert config.autocompaction_threshold == 250_000
        assert error is not None and "provider" in error

    def test_a_new_provider_brings_its_model(self) -> None:
        from opendatasci._tui.controller import updated_config

        config, error = updated_config(OpenDataSciConfig(), {"provider": "openai"})
        assert error is None
        assert config.model == PROVIDER_SPECS[Provider.OPENAI].default_model

    def test_an_invalid_desktop_setting_is_named_and_left_out(self) -> None:
        from opendatasci._tui.controller import updated_config

        config, error = updated_config(
            OpenDataSciConfig(), {"desktop_code_exec_timeout": -1, "deep_learning": True}
        )
        assert error is not None and "desktop_code_exec_timeout" in error
        assert config.desktop.code_exec_timeout == 1800
        assert config.desktop.deep_learning is True


class TestCoerceConfigValues:
    def test_invalid_values_are_dropped_and_valid_ones_kept(self) -> None:
        from opendatasci._tui.controller import _coerce_config_values

        changes, error = _coerce_config_values(
            {"worker_timeout_seconds": "soon", "name": "Ada", "desktop_code_exec_timeout": "60"}
        )
        assert changes == {"name": "Ada", "desktop_code_exec_timeout": 60}
        assert error is not None and "worker_timeout_seconds" in error

    def test_already_typed_persisted_values_are_kept_as_is(self) -> None:
        # settings.yaml stores ``deep_learning: false`` as a YAML bool; turning it
        # into the (truthy) string "False" would silently enable deep learning.
        from opendatasci._tui.controller import _coerce_config_values

        changes, error = _coerce_config_values({"deep_learning": False})
        assert changes == {"deep_learning": False}
        assert error is None


class TestAgentMessageDelivery:
    """Messages from other agents in the workspace start a turn when idle."""

    @staticmethod
    def _manager_with(*contents: str) -> MagicMock:
        from datetime import datetime, timezone

        from opendatasci.communication import InterAgentMessage

        messages = [
            InterAgentMessage(
                message_id=f"m{i}",
                sender_id="other",
                content=c,
                sent_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            )
            for i, c in enumerate(contents)
        ]
        manager = MagicMock()
        manager.has_messages = AsyncMock(side_effect=lambda: bool(messages))

        async def receive() -> list[InterAgentMessage]:
            drained = list(messages)
            messages.clear()
            return drained

        manager.receive = AsyncMock(side_effect=receive)
        return manager

    async def test_idle_agent_gets_a_turn(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        mock_service.cross_session_manager = self._manager_with("done with notes.md")
        mock_service.astream.return_value = _aiter()
        loaded_controller._agent_running = False

        await loaded_controller._deliver_agent_messages_if_idle()

        batch = mock_service.astream.call_args[0][0]
        assert [item.origin for item in batch] == [MessageOrigin.AGENT]
        assert "done with notes.md" in batch[0].content[0]["text"]
        assert "other" in batch[0].content[0]["text"]

    async def test_never_shown_in_the_chat_when_idle(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        mock_service.cross_session_manager = self._manager_with("secret plan")
        mock_service.astream.return_value = _aiter()
        loaded_controller._agent_running = False

        await loaded_controller._deliver_agent_messages_if_idle()

        assert mock_service.astream.called
        loaded_controller._ui.add_message.assert_not_called()

    async def test_never_shown_in_the_chat_after_a_turn(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        mock_service.cross_session_manager = self._manager_with("secret plan")
        mock_service.task_manager.has_task_updates.return_value = False
        mock_service.is_user_input_required.return_value = False
        mock_service.astream.side_effect = lambda *_: _aiter()

        await loaded_controller._drain_loop()

        assert mock_service.astream.called
        loaded_controller._ui.add_message.assert_not_called()

    async def test_running_agent_picks_messages_up_itself(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        manager = self._manager_with("hi")
        mock_service.cross_session_manager = manager
        loaded_controller._agent_running = True

        await loaded_controller._deliver_agent_messages_if_idle()

        assert not mock_service.astream.called
        manager.receive.assert_not_called()

    async def test_waits_while_the_user_must_answer(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        mock_service.cross_session_manager = self._manager_with("hi")
        mock_service.is_user_input_required.return_value = True
        loaded_controller._agent_running = False

        await loaded_controller._deliver_agent_messages_if_idle()

        assert not mock_service.astream.called

    async def test_nothing_without_messaging(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        loaded_controller._agent_running = False
        await loaded_controller._deliver_agent_messages_if_idle()
        assert not mock_service.astream.called

    async def test_messages_arriving_during_a_turn_get_the_next_turn(
        self, loaded_controller: CLIController, mock_service: MagicMock
    ) -> None:
        mock_service.cross_session_manager = self._manager_with("late")
        mock_service.astream.return_value = _aiter()

        await loaded_controller._drain_loop()

        batch = mock_service.astream.call_args[0][0]
        assert [item.origin for item in batch] == [MessageOrigin.AGENT]


class TestSetDeepLearning:
    def test_updates_the_base_config(self, controller) -> None:
        assert controller.base_config.desktop.deep_learning is False

        controller.set_deep_learning(True)

        assert controller.base_config.desktop.deep_learning is True
        assert "deep_learning" in controller.base_config.desktop.model_fields_set


# ---------------------------------------------------------------------------
# CLIController — MCP servers from a --config file and from mcp.json
# ---------------------------------------------------------------------------


class TestMcpServersFromConfigFile:
    async def test_boot_uses_the_config_file_servers_and_mcp_json(self, mock_ui: MagicMock) -> None:
        from opendatasci.tools.mcp import MCPServerSpec

        from_file = MCPServerSpec(name="file-only", url="http://a")
        overridden = MCPServerSpec(name="old", url="http://b")
        from_json = [
            MCPServerSpec(name="new", url="http://b"),
            MCPServerSpec(name="c", url="http://c"),
        ]
        ctrl = CLIController(
            ui=mock_ui,
            workspace_path="/fake/data.csv",
            datasci_config=OpenDataSciConfig(desktop={"mcp_servers": [from_file, overridden]}),
            session_id="cafebabe",
        )
        agent = MagicMock()
        agent.__aenter__ = AsyncMock(return_value=agent)
        agent.__aexit__ = AsyncMock(return_value=None)
        agent._workspace.get_reference.return_value = "/tmp/fake_workspace"
        create_agent = MagicMock(return_value=agent)
        info = MagicMock(is_directory=False, workspaces=[{"name": "data.csv"}], workspace_count=1)

        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pathlib.Path.is_dir", return_value=False),
            patch("opendatasci._tui.controller.create_desktop_agent", create_agent),
            patch("opendatasci._tui.controller.OpenDataSciTuiService"),
            patch("opendatasci._tui.session.CLISessionInfo.from_path", return_value=info),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=from_json),
            patch("pathlib.Path.resolve", return_value=Path("/fake/data.csv")),
        ):
            await ctrl.boot()

        # mcp.json's entry wins for a URL in both: it is the one /config edits.
        assert create_agent.call_args.kwargs["config"].desktop.mcp_servers == [
            from_file,
            *from_json,
        ]


# ---------------------------------------------------------------------------
# /resume
# ---------------------------------------------------------------------------


def _conversation(session_id: str, first_message: str) -> DesktopConversation:
    return DesktopConversation(
        session_id=session_id,
        database=Path(f"/tmp/opendatasci-x/state/checkpoints/{session_id}.sqlite"),
        updated_at=datetime(2026, 12, 18, 9, 30),
        first_message=first_message,
    )


class TestResume:
    @pytest.fixture
    def resumable(self, loaded_controller: CLIController, mock_service: MagicMock):
        from opendatasci.agents.agents import ConversationTurn, Transcript

        loaded_controller._workspace_root = Path("/data")
        conversations = [
            _conversation("newer", "Which model\nis best?"),
            _conversation("older", "Plot sales"),
        ]
        mock_service.get_transcript = AsyncMock(
            return_value=Transcript(
                turns=[ConversationTurn(user_message="Plot sales", agent_response="Done.")]
            )
        )
        with (
            patch(
                "opendatasci._tui.controller.list_desktop_conversations",
                AsyncMock(return_value=conversations),
            ) as listing,
            patch("opendatasci._tui.controller.import_desktop_conversation", AsyncMock()) as copy,
            patch.object(
                loaded_controller, "_rebuild_agent", AsyncMock(return_value=None)
            ) as rebuild,
        ):
            yield listing, copy, rebuild

    @staticmethod
    def _shown(mock_ui: MagicMock) -> list[tuple[str, str]]:
        return [call.args for call in mock_ui.add_message.call_args_list]

    async def test_lists_the_workspaces_other_conversations(
        self, loaded_controller: CLIController, mock_ui: MagicMock, resumable
    ) -> None:
        listing, _, rebuild = resumable
        await loaded_controller.on_submit("/resume")
        listing.assert_awaited_once_with(Path("/data"), current_session_id="testsid0")
        [(role, text)] = self._shown(mock_ui)
        assert role == "agent"
        assert "1. Which model is best?" in text
        assert "2. Plot sales" in text
        assert "2026-12-18 09:30" in text
        assert "/resume 1" in text
        rebuild.assert_not_awaited()

    async def test_says_when_there_is_none(
        self, loaded_controller: CLIController, mock_ui: MagicMock, resumable
    ) -> None:
        listing, _, _ = resumable
        listing.return_value = []
        await loaded_controller.on_submit("/resume")
        [(_, text)] = self._shown(mock_ui)
        assert "No earlier conversations" in text

    async def test_carries_on_the_chosen_one(
        self, loaded_controller: CLIController, mock_ui: MagicMock, resumable
    ) -> None:
        _, copy, rebuild = resumable
        await loaded_controller.on_submit("/resume 2")
        copy.assert_awaited_once_with(_conversation("older", "Plot sales"))
        assert rebuild.await_args.kwargs["session_id"] == "older"
        mock_ui.clear_messages.assert_called_once()
        assert self._shown(mock_ui) == [("user", "Plot sales"), ("agent", "Done.")]

    async def test_shows_that_earlier_turns_were_compacted(
        self,
        loaded_controller: CLIController,
        mock_service: MagicMock,
        mock_ui: MagicMock,
        resumable,
    ) -> None:
        from opendatasci.agents.agents import Transcript

        mock_service.get_transcript.return_value = Transcript(compacted=True)
        await loaded_controller.on_submit("/resume 1")
        [(role, text)] = self._shown(mock_ui)
        assert role == "agent" and "compacted" in text

    async def test_asks_a_pending_question_again(
        self,
        loaded_controller: CLIController,
        mock_service: MagicMock,
        mock_ui: MagicMock,
        resumable,
    ) -> None:
        from opendatasci.agents.agents import Transcript
        from opendatasci.streaming import InputRequiredEvent

        mock_service.get_transcript.return_value = Transcript(
            pending=InputRequiredEvent(content="Which column?", choices=["a", "b"])
        )
        await loaded_controller.on_submit("/resume 1")
        assert loaded_controller.awaiting_choice is True
        assert "Which column?" in self._shown(mock_ui)[-1][1]

    async def test_asks_a_pending_approval_again(
        self,
        loaded_controller: CLIController,
        mock_service: MagicMock,
        mock_ui: MagicMock,
        resumable,
    ) -> None:
        from opendatasci.agents.agents import Transcript

        mock_service.get_transcript.return_value = Transcript(
            pending=ApprovalRequiredEvent(command="rm x", description="Deletes x.")
        )
        await loaded_controller.on_submit("/resume 1")
        assert loaded_controller.awaiting_approval is True
        mock_ui.show_approval_prompt.assert_called_once_with("Deletes x.", "")

    @pytest.mark.parametrize("choice", ["3", "0", "x"])
    async def test_refuses_a_number_not_listed(
        self, loaded_controller: CLIController, mock_ui: MagicMock, resumable, choice: str
    ) -> None:
        _, copy, rebuild = resumable
        await loaded_controller.on_submit(f"/resume {choice}")
        copy.assert_not_awaited()
        rebuild.assert_not_awaited()
        [(_, text)] = self._shown(mock_ui)
        assert "/resume" in text

    async def test_reports_a_failed_switch(
        self, loaded_controller: CLIController, mock_ui: MagicMock, resumable
    ) -> None:
        _, _, rebuild = resumable
        rebuild.return_value = "boom"
        await loaded_controller.on_submit("/resume 1")
        mock_ui.clear_messages.assert_not_called()
        [(_, text)] = self._shown(mock_ui)
        assert "boom" in text

    async def test_not_while_the_agent_runs(
        self, loaded_controller: CLIController, mock_ui: MagicMock, resumable
    ) -> None:
        listing, _, _ = resumable
        loaded_controller._agent_running = True
        await loaded_controller.resume("1")
        listing.assert_not_awaited()
        [(_, text)] = self._shown(mock_ui)
        assert "stop it first" in text


class TestRebuildKeepsWatchers:
    """After /config or /resume swaps in a new agent, the TUI still hears of
    its background tasks."""

    @staticmethod
    def _agent(listened: list[str], name: str) -> MagicMock:
        async def listen():
            listened.append(name)
            await asyncio.Event().wait()
            yield  # pragma: no cover

        agent = MagicMock()
        agent.workspace.get_reference.return_value = "/fake"
        agent.task_manager.listen_task_updates = listen
        agent.task_manager.list_tasks = AsyncMock(return_value=[])
        return agent

    async def test_watches_the_new_agents_background_tasks(self, controller: CLIController) -> None:
        listened: list[str] = []
        agents = iter([self._agent(listened, "first"), self._agent(listened, "second")])

        @asynccontextmanager
        async def create_agent(*args, **kwargs):
            yield next(agents)

        with (
            patch("opendatasci._tui.controller.create_desktop_agent", side_effect=create_agent),
            patch("opendatasci._tui.controller.load_global_mcp_servers", return_value=[]),
            patch("opendatasci._tui.session.CLISessionInfo.from_path", return_value=MagicMock()),
        ):
            await controller.boot()
            await asyncio.sleep(0)
            assert await controller._rebuild_agent(controller.base_config) is None
            await asyncio.sleep(0)
        await controller.close()

        assert listened == ["first", "second"]
