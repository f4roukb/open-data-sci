"""Component tests: ``opendatasci._tui.app`` — the Textual app shell and CLI entry.

Two seams are exercised:

* ``OpenDataSciApp`` run headless with a stubbed ``CLIController``: composition,
  the UIAdapter methods the controller calls back into, input submission,
  approval decisions, quit/stop semantics, and history/completion key routing.
* ``main()``: argument parsing and ``OpenDataSciConfig`` assembly for the
  default, ``--config`` and ``--api-key`` paths, with the app itself replaced
  by a recording stub.
"""

import asyncio
import contextlib
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from textual.app import App
from textual.screen import Screen
from textual.widgets import Static

import opendatasci._tui.app as app_module
import opendatasci._tui.config.config_tree as config_tree
from opendatasci._tui.adapter import SubmitAction
from opendatasci._tui.app import OpenDataSciApp, main
from opendatasci._tui.chat.widgets import (
    ActivityLine,
    AppHeader,
    ChatPane,
    CommandApprovalPrompt,
    CompletionPopup,
    MessageBubble,
    PendingMessageBubble,
    SmartInput,
    ToolCallBlock,
    TurnStatusBar,
    WorkspacePanel,
)
from opendatasci._tui.screens.setup_screen import SetupScreen
from opendatasci._tui.screens.startup_wizard_screen import StartupWizardScreen
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS, Provider
from opendatasci.sandbox.desktop import SystemDependencyStatus

# ---------------------------------------------------------------------------
# OpenDataSciApp with a stubbed controller
# ---------------------------------------------------------------------------


def _make_controller_stub(workspace_path: str) -> MagicMock:
    stub = MagicMock()
    stub.provider = "anthropic"
    stub.model = "claude-sonnet-5-5"
    stub._workspace_path = workspace_path
    stub.agent_running = False
    stub.awaiting_choice = False
    stub.has_completion_matches = False
    stub.has_paste_attachment = False
    stub.accept_completion = MagicMock(return_value=False)
    stub.boot = AsyncMock()
    stub.close = AsyncMock()
    stub.stop_agent = AsyncMock()
    stub.reset = AsyncMock()
    stub.clear_conv = AsyncMock()
    stub.compact = AsyncMock()
    stub.send_queued = AsyncMock()
    stub.run_agent = AsyncMock()
    stub.resume_with_input = AsyncMock()
    stub.resume_with_approval = AsyncMock()
    stub.on_submit = AsyncMock(return_value=(SubmitAction.NONE, ""))
    stub.awaiting_approval = False
    stub.cycle_completion = MagicMock(return_value=False)
    stub.cancel_choice = AsyncMock(return_value=None)
    return stub


def _skip_wizard_on_mount(self) -> None:
    """Bypass the startup wizard: focus input and boot immediately.

    Used by tests that exercise chat/input behavior, not the wizard itself
    (that gets its own tests below) — mirrors the pre-wizard on_mount body.
    """
    self._quit_requested = False
    self._quit_timer = None
    self.query_one("#user-input", SmartInput).focus()
    self._boot()


@pytest.fixture
async def running_app(tmp_path, datasci_config):
    """Yield ``(app, pilot, controller_stub)`` for a headless OpenDataSciApp."""
    stub = _make_controller_stub(str(tmp_path))
    with (
        patch.object(app_module, "CLIController", return_value=stub),
        patch.object(OpenDataSciApp, "on_mount", _skip_wizard_on_mount),
    ):
        app = OpenDataSciApp(
            workspace_path=str(tmp_path),
            session_id="sess",
            datasci_config=datasci_config,
        )
        async with app.run_test(size=(100, 40)) as pilot:
            yield app, pilot, stub


class TestAppShell:
    async def test_composes_header_chat_pane_and_boots_controller(self, running_app) -> None:
        app, pilot, stub = running_app
        assert app.query_one(AppHeader) is not None
        assert app.query_one(ChatPane) is not None
        assert app.focused is app.query_one("#user-input", SmartInput)
        stub.boot.assert_awaited_once()

    async def test_css_variables_expose_theme_palette(self, running_app) -> None:
        app, _, _ = running_app
        variables = app.get_css_variables()
        assert "ods-accent" in variables
        assert "ods-text-primary" in variables
        assert "ods-warning-bg" in variables

    async def test_adapter_methods_drive_chat_pane(self, running_app) -> None:
        app, pilot, _ = running_app
        bubble = app.add_message("user", "hi")
        assert isinstance(bubble, MessageBubble)
        app.add_divider()
        assert isinstance(app.add_turn_status_bar(), TurnStatusBar)
        assert isinstance(app.add_pending_message("queued"), PendingMessageBubble)
        assert isinstance(app.add_ephemeral_block("", "tool", "summary"), ToolCallBlock)
        assert isinstance(app.add_task_block("", ["w1"]), ToolCallBlock)
        assert isinstance(app.add_activity("Thinking"), ActivityLine)
        await pilot.pause()

        app.clear_messages()
        await pilot.pause()
        assert not list(app.query(MessageBubble))

    async def test_selecting_text_with_the_mouse_copies_it(self, running_app) -> None:
        app, pilot, _ = running_app
        bubble = app.add_message("user", "The revenue grew by 12 percent.")
        await pilot.pause()
        text = bubble.query_one(Static)
        copied: list[str] = []
        with patch.object(app, "copy_to_clipboard", copied.append):
            await pilot.mouse_down(text, offset=(0, 0))
            await pilot.hover(text, offset=(16, 0))
            assert copied == []  # not while dragging
            await pilot.mouse_up(text, offset=(16, 0))
            await pilot.pause()

        assert len(copied) == 1
        assert copied[0].strip()
        assert copied[0] in "The revenue grew by 12 percent."

    async def test_copying_also_uses_the_desktop_clipboard(self, running_app) -> None:
        # Some terminals (GNOME's, built on VTE) ignore the terminal's way of copying.
        app, pilot, _ = running_app
        with (
            patch.object(app_module.system_clipboard, "copy", return_value=True) as copy,
            patch.object(app, "notify") as notify,
        ):
            app.copy_to_clipboard("The revenue grew.")

        copy.assert_called_once_with("The revenue grew.", OpenDataSciConfig().operating_system)
        assert notify.call_args.args == ("Copied",)

    async def test_copying_without_the_desktop_tool_says_what_to_install(self, running_app) -> None:
        app, pilot, _ = running_app
        with (
            patch.object(app_module.system_clipboard, "copy", return_value=False),
            patch.object(
                app_module.system_clipboard, "missing_package", return_value="wl-clipboard"
            ),
            patch.object(app, "notify") as notify,
        ):
            app.copy_to_clipboard("x")

        assert "wl-clipboard" in notify.call_args.args[0]

    async def test_copying_where_nothing_is_missing_says_nothing(self, running_app) -> None:
        # Over SSH, say: only the terminal can copy, and nothing can be installed to help.
        app, pilot, _ = running_app
        with (
            patch.object(app_module.system_clipboard, "copy", return_value=False),
            patch.object(app_module.system_clipboard, "missing_package", return_value=None),
            patch.object(app, "notify") as notify,
        ):
            app.copy_to_clipboard("x")

        notify.assert_not_called()

    async def test_pasting_reads_the_system_clipboard(self, running_app) -> None:
        app, _, _ = running_app
        with patch.object(app_module.system_clipboard, "paste", return_value="from elsewhere"):
            assert app.clipboard == "from elsewhere"

    async def test_without_the_system_clipboard_pasting_uses_what_was_copied_here(
        self, running_app
    ) -> None:
        app, _, _ = running_app
        with (
            patch.object(app_module.system_clipboard, "copy", return_value=False),
            patch.object(app_module.system_clipboard, "missing_package", return_value=None),
            patch.object(app_module.system_clipboard, "paste", return_value=None),
        ):
            app.copy_to_clipboard("copied here")
            assert app.clipboard == "copied here"

    async def test_a_file_link_reveals_the_file(self, running_app, tmp_path) -> None:
        app, _, _ = running_app
        file = tmp_path / "report.md"
        with patch.object(app_module, "reveal_in_file_manager") as reveal:
            app.open_url(file.as_uri())
            await app.workers.wait_for_complete()

        reveal.assert_called_once_with(file, OpenDataSciConfig().operating_system)

    async def test_a_web_link_opens_in_the_browser(self, running_app) -> None:
        app, _, _ = running_app
        with (
            patch.object(app_module, "reveal_in_file_manager") as reveal,
            patch.object(App, "open_url") as browser,
        ):
            app.open_url("https://example.com")

        reveal.assert_not_called()
        browser.assert_called_once_with("https://example.com", new_tab=True)

    async def test_paths_in_agent_messages_are_links(self, running_app, tmp_path) -> None:
        app, pilot, _ = running_app
        (tmp_path / "report.md").write_text("# Report\n")
        app.set_workspace_root(tmp_path)
        bubble = app.add_message("agent", "")
        await bubble.append("Saved to `report.md`.")
        await bubble.finish()
        await pilot.pause()

        with patch.object(app_module, "reveal_in_file_manager") as reveal:
            paragraph = bubble.query_one("MarkdownParagraph")
            await pilot.click(paragraph, offset=(len("Saved to "), 0))
            await app.workers.wait_for_complete()

        reveal.assert_called_once_with(tmp_path / "report.md", OpenDataSciConfig().operating_system)

    async def test_a_click_without_a_selection_copies_nothing(self, running_app) -> None:
        app, pilot, _ = running_app
        bubble = app.add_message("agent", "The revenue grew by 12 percent.")
        await pilot.pause()
        with patch.object(app, "copy_to_clipboard") as copy:
            await pilot.click(bubble, offset=(2, 1))
            await pilot.pause()

        copy.assert_not_called()

    async def test_updates_sit_on_consecutive_lines(self, running_app) -> None:
        app, pilot, _ = running_app
        first = app.add_ephemeral_block("Loading the data.", "", "")
        second = app.add_ephemeral_block("Checking for missing values.", "", "")
        answer = app.add_message("agent", "")
        await answer.append("No values are missing.")
        await pilot.pause()

        assert second.region.y == first.region.y + 1
        assert answer.region.y == second.region.y + 2  # one blank line

    async def test_a_tool_status_keeps_its_blank_line(self, running_app) -> None:
        app, pilot, _ = running_app
        update = app.add_ephemeral_block("Loading the data.", "", "")
        status = app.add_ephemeral_block("", "Execute", "Loading data")
        await pilot.pause()

        assert status.region.y == update.region.y + 2

    async def test_adapter_input_and_header_helpers(self, running_app) -> None:
        app, pilot, _ = running_app
        inp = app.query_one("#user-input", SmartInput)

        app.set_input_placeholder("waiting…")
        assert inp.placeholder == "waiting…"

        app.set_input_value("hello", cursor=2)
        assert inp.value == "hello"
        assert inp.cursor_position == 2

        app.add_input_class("busy")
        assert inp.has_class("busy")
        app.remove_input_class("busy")
        assert not inp.has_class("busy")

        app.set_workspace("ws-name")
        app.show_completion(["a.csv"], 0)
        assert app.query_one(CompletionPopup).has_class("active")
        app.hide_completion()
        assert not app.query_one(CompletionPopup).has_class("active")

        app.show_workspace_panel(["a.csv"])
        await pilot.pause()
        assert app.query_one(WorkspacePanel).has_class("active")

    async def test_submit_runs_agent_and_records_history(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.on_submit.return_value = (SubmitAction.RUN, "the query")
        inp = app.query_one("#user-input", SmartInput)
        inp.value = "analyse this"
        await pilot.press("enter")
        await pilot.pause()

        stub.on_submit.assert_awaited_once_with("analyse this")
        stub.run_agent.assert_awaited_once_with("the query")
        assert inp.value == ""
        assert inp._input_history._history == ["analyse this"]

    async def test_submit_quit_action_exits_app(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.on_submit.return_value = (SubmitAction.QUIT, "")
        app.exit = MagicMock()
        inp = app.query_one("#user-input", SmartInput)
        inp.value = "/exit"
        await pilot.press("enter")
        await pilot.pause()
        app.exit.assert_called_once()

    async def test_blank_submission_is_not_pushed_to_history(self, running_app) -> None:
        app, pilot, stub = running_app
        inp = app.query_one("#user-input", SmartInput)
        inp.value = "   "
        await pilot.press("enter")
        await pilot.pause()
        stub.on_submit.assert_awaited_once_with("")
        assert inp._input_history._history == []

    async def test_paste_message_is_forwarded_to_controller(self, running_app) -> None:
        app, pilot, stub = running_app
        inp = app.query_one("#user-input", SmartInput)
        inp.post_message(SmartInput.Pasted("a\nb"))
        await pilot.pause()
        stub.on_paste.assert_called_once_with("a\nb")

    async def test_input_changes_are_forwarded_to_controller(self, running_app) -> None:
        app, pilot, stub = running_app
        await pilot.press("@", "s", "a", "l")
        await pilot.pause()
        stub.on_input_changed.assert_called_with("@sal")

    async def test_approval_decision_resumes_agent(self, running_app) -> None:
        app, pilot, stub = running_app
        app.query_one(ChatPane).show_approval_prompt("cmd", "Do it?", "")
        await pilot.pause()
        await pilot.press("up", "enter")
        await pilot.pause()

        stub.resume_with_approval.assert_awaited_once_with(True)
        assert app.focused is app.query_one("#user-input", SmartInput)

    @pytest.mark.parametrize(
        ("typed", "sent"),
        [
            ("hello", "enter"),  # it is queued, and the agent still needs an answer
            ("hello", "tab"),
        ],
    )
    async def test_the_user_goes_from_typing_to_the_approval(
        self, running_app, typed, sent
    ) -> None:
        app, pilot, stub = running_app
        await pilot.press(*typed)
        app.show_approval_prompt("cmd", "Do it?", "")
        stub.awaiting_approval = True
        await pilot.pause()
        assert app.focused is app.query_one("#user-input", SmartInput)

        await pilot.press(sent)
        await pilot.pause()
        assert app.focused is app.query_one(CommandApprovalPrompt)
        stub.resume_with_approval.assert_not_awaited()

    async def test_the_user_can_write_while_the_conversation_is_compacted(
        self, running_app
    ) -> None:
        app, pilot, stub = running_app
        done = asyncio.Event()
        stub.on_submit = AsyncMock(return_value=(SubmitAction.COMPACT, "keep the scores"))
        stub.compact = AsyncMock(side_effect=lambda _: done.wait())
        await pilot.press("x", "enter", "h", "i")
        stub.compact.assert_awaited_once_with("keep the scores")
        assert app.query_one("#user-input", SmartInput).value == "hi"
        done.set()


class TestQuitSemantics:
    async def test_ctrl_c_while_idle_requires_double_press(self, running_app) -> None:
        app, pilot, stub = running_app
        app.exit = MagicMock()
        await pilot.press("ctrl+c")
        assert app._quit_requested is True
        app.exit.assert_not_called()
        await pilot.press("ctrl+c")
        app.exit.assert_called_once()

    async def test_ctrl_c_while_agent_running_stops_agent_instead(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.agent_running = True
        app.exit = MagicMock()
        await pilot.press("ctrl+c")
        stub.stop_agent.assert_awaited_once()
        app.exit.assert_not_called()
        assert app._quit_requested is False

    async def test_quit_request_resets_after_timeout(self, running_app) -> None:
        app, pilot, stub = running_app
        await pilot.press("ctrl+c")
        assert app._quit_requested is True
        app._reset_quit_request()
        assert app._quit_requested is False
        app.exit = MagicMock()
        await pilot.press("ctrl+c")
        app.exit.assert_not_called()  # back to first-press semantics

    async def test_quit_action_exits_immediately(self, running_app) -> None:
        # There is no direct quit key (Ctrl+C double-press and /exit are the
        # user-facing paths); the action itself must still exit unconditionally.
        app, pilot, stub = running_app
        app.exit = MagicMock()
        await app.run_action("quit")
        app.exit.assert_called_once()


class TestKeyRouting:
    async def test_ctrl_l_clears(self, running_app) -> None:
        app, pilot, stub = running_app
        await pilot.press("ctrl+l")
        stub.clear_conv.assert_awaited_once()

    async def test_up_down_cycle_completion_when_matches_active(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.has_completion_matches = True
        stub.cycle_completion = MagicMock(return_value=True)
        app.query_one("#user-input", SmartInput).value = "@sal"
        await pilot.pause()
        await pilot.press("down")
        stub.cycle_completion.assert_called_with("@sal", direction=1)
        await pilot.press("up")
        stub.cycle_completion.assert_called_with("@sal", direction=-1)

    async def test_up_navigates_history_when_no_completion(self, running_app) -> None:
        app, pilot, stub = running_app
        inp = app.query_one("#user-input", SmartInput)
        inp.push_history("previous command")
        await pilot.press("up")
        assert inp.value == "previous command"

    async def test_up_moves_through_wrapped_text_before_history(self, running_app) -> None:
        app, pilot, stub = running_app
        inp = app.query_one("#user-input", SmartInput)
        inp.push_history("previous command")
        text = "a" * (inp.size.width + 5)  # two rows
        inp.value = text
        await pilot.pause()
        await pilot.press("up")
        assert inp.value == text
        await pilot.press("up")
        assert inp.value == "previous command"

    async def test_up_with_no_history_resets_completing_flag(self, running_app) -> None:
        app, pilot, stub = running_app
        await pilot.press("up")
        stub.suppress_next_input_change.assert_called_once()
        stub.cancel_input_change_suppression.assert_called_once()

    async def test_escape_cancels_choice_and_resumes(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.awaiting_choice = True
        stub.cancel_choice = AsyncMock(return_value="resume-input")
        await pilot.press("escape")
        await pilot.pause()
        stub.cancel_choice.assert_called_once()
        stub.resume_with_input.assert_awaited_once_with("resume-input")

    async def test_escape_stops_running_agent(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.agent_running = True
        await pilot.press("escape")
        stub.stop_agent.assert_awaited_once()

    async def test_escape_only_dismisses_completion_when_one_is_open(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.agent_running = True
        stub.has_completion_matches = True
        await pilot.press("escape")
        stub.hide_completion.assert_called()
        stub.stop_agent.assert_not_awaited()

    async def test_tab_falls_back_to_focus_next_without_completion(self, running_app) -> None:
        app, pilot, stub = running_app
        stub.cycle_completion = MagicMock(return_value=False)
        await pilot.press("tab")
        await pilot.pause()
        stub.cycle_completion.assert_called_once()


async def test_controller_closed_on_unmount(tmp_path, datasci_config) -> None:
    stub = _make_controller_stub(str(tmp_path))
    with patch.object(app_module, "CLIController", return_value=stub):
        app = OpenDataSciApp(
            workspace_path=str(tmp_path), session_id="sess", datasci_config=datasci_config
        )
        async with app.run_test(size=(100, 40)):
            pass
    # Textual may unmount the app more than once during shutdown; the contract
    # is simply that the controller gets closed.
    stub.close.assert_awaited()


# ---------------------------------------------------------------------------
# Setup — the wizard collects every choice, then SetupScreen applies them
# ---------------------------------------------------------------------------


def _status(*, satisfied: bool) -> SystemDependencyStatus:
    return SystemDependencyStatus(
        satisfied=satisfied,
        platform="linux",
        supported=True,
        description="socat",
        manual_install_hint="sudo apt-get install -y socat",
    )


class _Setup:
    """An app whose host and saved files are stubbed, run headless."""

    def __init__(
        self,
        tmp_path,
        config: OpenDataSciConfig,
        *,
        missing_selection: list[str] = (),
        packages_installed: bool = True,
        env_ready: bool | None = True,
        secrets: dict[str, str] | None = None,
        clipboard_package: str | None = None,
        first_launch: bool = False,
    ) -> None:
        self.clipboard_package = clipboard_package
        self.controller = _make_controller_stub(str(tmp_path))
        self.controller.base_config = config
        self.python_env = MagicMock()
        self.python_env.is_ready = AsyncMock(return_value=bool(env_ready))
        self.python_env.ensure = AsyncMock()
        self.factory = MagicMock(return_value=self.python_env)
        self.packages_installed = packages_installed
        self.secrets = secrets or {}
        with patch.object(app_module, "CLIController", return_value=self.controller):
            self.app = OpenDataSciApp(
                workspace_path=str(tmp_path),
                session_id="sess",
                datasci_config=config,
                missing_selection=list(missing_selection),
                create_python_env=None if env_ready is None else self.factory,
                first_launch=first_launch,
            )

    @contextlib.asynccontextmanager
    async def running(self):
        with (
            patch.object(app_module, "CLIController", return_value=self.controller),
            patch.object(
                app_module,
                "get_system_dependency_status",
                return_value=_status(satisfied=self.packages_installed),
            ),
            patch.object(
                app_module,
                "build_auto_install_command",
                return_value=["sudo", "apt-get", "install", "-y", "socat"],
            ),
            patch.object(
                app_module.system_clipboard,
                "missing_package",
                return_value=self.clipboard_package,
            ),
            patch.object(
                app_module,
                "build_linux_install_command",
                lambda packages: ["sudo", "apt-get", "install", "-y", *packages],
            ),
            patch.object(app_module, "load_secrets", return_value=self.secrets),
            # Every provider can be picked, whichever extras are installed here.
            patch.object(config_tree, "missing_client_message", return_value=None),
            patch.object(app_module, "save_settings_values") as self.save_settings,
            patch.object(app_module, "save_secret_values") as self.save_secrets,
        ):
            async with self.app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                yield pilot

    def titles(self, staged: dict[str, str]) -> list[str]:
        return [title for title, _leaves in self.app._wizard_steps(staged)]

    def staged(self, **values: str) -> dict[str, str]:
        return {**self.app._initial_staged, **values}


_ANTHROPIC = {"anthropic_api_key": "sk-ant"}


class TestSetupWizard:
    async def test_boots_straight_away_when_nothing_is_needed(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(tmp_path, datasci_config, secrets=_ANTHROPIC)
        async with setup.running():
            assert not isinstance(setup.app.screen, (StartupWizardScreen, SetupScreen))
        setup.controller.boot.assert_awaited_once()

    @pytest.mark.parametrize(
        "needs",
        [
            {"missing_selection": ["theme"]},
            {"packages_installed": False},
            {"env_ready": False},
            {"secrets": {}},  # the provider's API key
        ],
    )
    async def test_the_wizard_runs_first_and_changes_nothing_until_confirmed(
        self, tmp_path, datasci_config, needs
    ) -> None:
        setup = _Setup(tmp_path, datasci_config, **{"secrets": _ANTHROPIC, **needs})
        async with setup.running():
            assert isinstance(setup.app.screen, StartupWizardScreen)
            setup.save_settings.assert_not_called()
            setup.save_secrets.assert_not_called()
            setup.python_env.ensure.assert_not_called()
        setup.controller.boot.assert_not_awaited()

    @pytest.mark.parametrize("first_launch", [True, False])
    async def test_only_a_first_launch_is_welcomed(
        self, tmp_path, datasci_config, first_launch
    ) -> None:
        setup = _Setup(
            tmp_path, datasci_config, missing_selection=["theme"], first_launch=first_launch
        )
        async with setup.running():
            prompt = str(setup.app.screen.query_one("#wizard-prompt").render())
        assert ("first time" in prompt) is first_launch

    async def test_steps_follow_what_is_missing_in_order(self, tmp_path, datasci_config) -> None:
        setup = _Setup(
            tmp_path,
            datasci_config,
            missing_selection=[
                "secondary_model",
                "model",
                "secondary_provider",
                "provider",
                "theme",
            ],
            secrets=_ANTHROPIC,
        )
        async with setup.running():
            assert setup.titles(setup.staged()) == [
                "Choose a theme",
                "Choose your AI provider",
                "Choose a model",
                "Choose a provider for small tasks",
                "Choose a model for small tasks",
            ]

    async def test_api_keys_are_asked_for_the_chosen_providers_only(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(tmp_path, datasci_config, missing_selection=["provider"], secrets=_ANTHROPIC)
        async with setup.running():
            assert setup.titles(setup.staged(provider="anthropic")) == ["Choose your AI provider"]
            assert setup.titles(setup.staged(provider="openai")) == [
                "Choose your AI provider",
                "Enter your OpenAI API key",
            ]

    @pytest.mark.parametrize(
        ("provider", "title", "default"),
        [
            (
                "openai_compatible_server",
                "Enter your OpenAI-compatible server details",
                "http://localhost:8000/v1",
            ),
            ("ollama", "Enter your Ollama server URL", "http://localhost:11434"),
        ],
    )
    async def test_a_self_hosted_server_is_asked_for_its_url(
        self, tmp_path, datasci_config, provider, title, default
    ) -> None:
        setup = _Setup(tmp_path, datasci_config, missing_selection=["provider"], secrets=_ANTHROPIC)
        async with setup.running():
            steps = dict(setup.app._wizard_steps(setup.staged(provider=provider)))
            leaf = steps[title][0]
            assert leaf.field == "llm_server_base_url"
            assert leaf.text_default == default
            assert leaf.validate is not None
            assert leaf.validate("localhost:8080") is not None
            assert leaf.validate("http://localhost:8080/v1") is None

    async def test_the_server_is_set_up_before_its_model_is_picked(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(
            tmp_path, datasci_config, missing_selection=["provider", "model"], secrets=_ANTHROPIC
        )
        async with setup.running():
            assert setup.titles(setup.staged(provider="openai_compatible_server")) == [
                "Choose your AI provider",
                "Enter your OpenAI-compatible server details",
                "Choose a model",
            ]

    async def test_bedrock_asks_for_the_us_or_the_eu_before_the_model(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(
            tmp_path, datasci_config, missing_selection=["provider", "model"], secrets=_ANTHROPIC
        )
        async with setup.running():
            steps = setup.app._wizard_steps(setup.staged(provider="bedrock"))
            assert [title for title, _leaves in steps] == [
                "Choose your AI provider",
                "Choose your AWS region",
                "Choose a model",
            ]
            options = steps[1][1][0].options({})
            assert [(o.value, o.label) for o in options] == [
                ("us-east-1", "US"),
                ("eu-west-1", "EU"),
            ]

    async def test_picking_the_eu_in_the_wizard_picks_eu_models(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(
            tmp_path, datasci_config, missing_selection=["provider", "model"], secrets=_ANTHROPIC
        )
        async with setup.running():
            wizard = setup.app.screen
            assert isinstance(wizard, StartupWizardScreen)
            wizard._choose("bedrock")
            wizard._choose("eu-west-1")
            assert wizard._staged["model"] == "eu.anthropic.claude-opus-5-5"

    async def test_small_tasks_start_with_the_main_provider(self, tmp_path, datasci_config) -> None:
        missing = ["provider", "model", "secondary_provider", "secondary_model"]
        setup = _Setup(tmp_path, datasci_config, missing_selection=missing, secrets=_ANTHROPIC)
        async with setup.running():
            wizard = setup.app.screen
            assert isinstance(wizard, StartupWizardScreen)
            wizard._choose("openai")
            assert wizard._staged["secondary_provider"] == "openai"
            assert wizard._staged["secondary_model"] == "gpt-6-luna"

    async def test_the_server_api_key_may_be_left_empty(self, tmp_path, datasci_config) -> None:
        setup = _Setup(tmp_path, datasci_config, missing_selection=["provider"], secrets=_ANTHROPIC)
        async with setup.running():
            steps = dict(setup.app._wizard_steps(setup.staged(provider="openai_compatible_server")))
            _url, leaf = steps["Enter your OpenAI-compatible server details"]
            assert leaf.secret and leaf.allow_empty

            staged = setup.staged(
                provider="openai_compatible_server",
                llm_server_base_url="http://localhost:8080/v1",
                llm_server_api_key="",
            )
            _settings, secrets = setup.app._choices_to_save(staged)
            assert secrets == {"llm_server_base_url": "http://localhost:8080/v1"}

    async def test_a_shared_server_is_asked_about_once(self, tmp_path, datasci_config) -> None:
        setup = _Setup(
            tmp_path,
            datasci_config,
            missing_selection=["provider", "secondary_provider"],
            secrets=_ANTHROPIC,
        )
        async with setup.running():
            staged = setup.staged(
                provider="openai_compatible_server", secondary_provider="openai_compatible_server"
            )
            assert setup.titles(staged) == [
                "Choose your AI provider",
                "Enter your OpenAI-compatible server details",
                "Choose a provider for small tasks",
            ]

    async def test_a_saved_server_url_is_not_asked_again(self, tmp_path, datasci_config) -> None:
        secrets = {**_ANTHROPIC, "llm_server_base_url": "http://localhost:8080/v1"}
        setup = _Setup(tmp_path, datasci_config, missing_selection=["provider"], secrets=secrets)
        async with setup.running():
            staged = setup.staged(provider="openai_compatible_server")
            assert setup.titles(staged) == ["Choose your AI provider"]

    async def test_the_server_url_is_saved_with_the_credentials(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(tmp_path, datasci_config, missing_selection=["provider"], secrets=_ANTHROPIC)
        async with setup.running():
            staged = setup.staged(
                provider="openai_compatible_server", llm_server_base_url="http://localhost:8080/v1"
            )
            _settings, secrets = setup.app._choices_to_save(staged)
            assert secrets == {"llm_server_base_url": "http://localhost:8080/v1"}

    async def test_deep_learning_is_asked_only_when_the_environment_is_built(
        self, tmp_path
    ) -> None:
        unset = OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5")
        chosen = OpenDataSciConfig(
            provider="anthropic", model="claude-sonnet-5-5", desktop={"deep_learning": False}
        )
        for config, env_ready, asked in [
            (unset, False, True),
            (unset, True, False),
            (chosen, False, False),
        ]:
            setup = _Setup(tmp_path, config, env_ready=env_ready, secrets=_ANTHROPIC)
            async with setup.running():
                assert ("Will you use deep learning?" in setup.titles(setup.staged())) is asked

    async def test_the_last_page_reassures_without_the_details(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(
            tmp_path,
            datasci_config,
            packages_installed=False,
            env_ready=False,
            secrets={},
            clipboard_package="wl-clipboard",
        )
        async with setup.running():
            summary = setup.app._setup_summary()
        assert "few minutes" in summary
        assert "password" in summary  # sudo's prompt must not come as a surprise
        for detail in ("apt-get", "sudo", "socat", "wl-clipboard", ".opendatasci"):
            assert detail not in summary

    async def test_the_last_page_mentions_only_what_applies(self, tmp_path, datasci_config) -> None:
        setup = _Setup(tmp_path, datasci_config, env_ready=False, secrets=_ANTHROPIC)
        async with setup.running():
            summary = setup.app._setup_summary()
        assert "few minutes" in summary
        assert "password" not in summary

    async def test_the_last_page_says_when_a_tool_has_to_be_installed_by_hand(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(tmp_path, datasci_config, packages_installed=False)
        async with setup.running():
            with patch.object(app_module, "build_auto_install_command", return_value=None):
                summary = setup.app._setup_summary()
        assert "show you how" in summary
        assert "password" not in summary

    async def test_the_clipboard_tool_alone_does_not_open_the_wizard(
        self, tmp_path, datasci_config
    ) -> None:
        # It is optional: asking at every start until it's installed would nag.
        setup = _Setup(
            tmp_path, datasci_config, secrets=_ANTHROPIC, clipboard_package="wl-clipboard"
        )
        async with setup.running():
            assert not isinstance(setup.app.screen, (StartupWizardScreen, SetupScreen))
        setup.controller.boot.assert_awaited_once()

    async def test_confirming_installs_the_clipboard_tool(self, tmp_path, datasci_config) -> None:
        setup = _Setup(tmp_path, datasci_config, env_ready=False, clipboard_package="wl-clipboard")
        created: list[dict] = []

        def setup_screen(**kwargs):
            created.append(kwargs)
            return Screen()

        async with setup.running() as pilot:
            with patch.object(app_module, "SetupScreen", setup_screen):
                setup.app._on_setup_confirmed(setup.staged())
                await pilot.pause()

        [kwargs] = created
        assert kwargs["clipboard_package"] == "wl-clipboard"

    async def test_confirming_runs_the_setup(self, tmp_path, datasci_config) -> None:
        setup = _Setup(tmp_path, datasci_config, packages_installed=False, env_ready=False)
        created: list[dict] = []

        def setup_screen(**kwargs):
            created.append(kwargs)
            return Screen()

        async with setup.running() as pilot:
            with patch.object(app_module, "SetupScreen", setup_screen):
                setup.app._on_setup_confirmed(setup.staged(deep_learning="true"))
                await pilot.pause()

        [kwargs] = created
        assert kwargs["install_system_packages"] is True
        assert kwargs["python_env"] is setup.python_env
        setup.factory.assert_called_with(True)

    async def test_going_back_from_the_setup_reopens_the_wizard_on_its_last_page(
        self, tmp_path, datasci_config
    ) -> None:
        setup = _Setup(tmp_path, datasci_config, packages_installed=False)
        async with setup.running() as pilot:
            staged = setup.staged()
            setup.app.screen.dismiss()
            setup.app._back_to_wizard(staged)
            await pilot.pause()

            assert isinstance(setup.app.screen, StartupWizardScreen)
            assert setup.app.screen._at_summary

    async def test_finishing_saves_and_applies_the_choices_then_boots(self, tmp_path) -> None:
        from opendatasci._tui.style import theme as _theme

        config = OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5")
        setup = _Setup(tmp_path, config, missing_selection=["theme", "provider"], env_ready=False)
        async with setup.running() as pilot:
            try:
                staged = setup.staged(
                    theme="light",
                    provider="openai",
                    secondary_provider="openai",
                    openai_api_key="sk-oa",
                    anthropic_api_key="sk-ant",  # typed, then the user went back to openai
                    deep_learning="true",
                )
                setup.app._finish_setup(staged)
                await pilot.pause()

                setup.save_settings.assert_called_once_with(
                    {"theme": "light", "provider": "openai", "deep_learning": True}
                )
                setup.save_secrets.assert_called_once_with({"openai_api_key": "sk-oa"})
                setup.controller.set_deep_learning.assert_called_once_with(True)
                applied = setup.controller.apply_config_updates.call_args.args[0]
                assert applied["provider"] == "openai"
                assert applied["openai_api_key"] == "sk-oa"
                assert "anthropic_api_key" not in applied
                assert _theme.active_name == "light"
                setup.controller.boot.assert_awaited_once()
            finally:
                _theme.set_active("dark (colorblind)")


# ---------------------------------------------------------------------------
# main() — CLI argument parsing and config assembly
# ---------------------------------------------------------------------------


@pytest.fixture
def app_cls_stub():
    """Patch OpenDataSciApp inside main() and capture its constructor kwargs."""
    with (
        patch.object(app_module, "OpenDataSciApp") as cls,
        patch.object(app_module, "load_secrets", return_value={}),
        patch.object(app_module, "load_settings", return_value={}),
    ):
        cls.return_value.run = MagicMock()
        yield cls


def _run_main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["opendatasci", *argv])
    main()


@pytest.mark.parametrize(
    ("arguments", "dotenv", "message"),
    [
        (["--config", "missing.yaml"], "", "Can't read the config file missing.yaml"),
        (["--config", "bad.yaml"], "", "Invalid config file bad.yaml"),
        ([], "OPENDATASCI_FOO=1\n", "OPENDATASCI_FOO in .env is not a setting"),
    ],
    ids=["missing", "mistakes", "dotenv"],
)
def test_a_mistake_in_the_settings_ends_the_command_with_one_line(
    tmp_path: Path, arguments: list[str], dotenv: str, message: str
) -> None:
    """The command itself, run in a shell: no traceback, and it fails."""
    (tmp_path / "bad.yaml").write_text("provider: nope\n")
    (tmp_path / ".env").write_text(dotenv)
    run = subprocess.run(
        [sys.executable, "-c", "from opendatasci._tui.app import main; main()", ".", *arguments],
        cwd=tmp_path, env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert run.returncode == 1
    assert message in run.stderr
    assert len(run.stderr.splitlines()) == 1, run.stderr


class TestMainArgParsing:
    def test_defaults_to_anthropic_provider_and_model(
        self, monkeypatch, app_cls_stub, tmp_path
    ) -> None:
        data = tmp_path / "d.csv"
        data.write_text("a\n1\n")
        _run_main(monkeypatch, str(data))
        kwargs = app_cls_stub.call_args.kwargs
        config: OpenDataSciConfig = kwargs["datasci_config"]
        assert kwargs["workspace_path"] == str(data)
        assert config.provider == Provider.ANTHROPIC
        assert config.model == PROVIDER_SPECS[Provider.ANTHROPIC].default_model
        assert config.secondary_provider == Provider.ANTHROPIC
        app_cls_stub.return_value.run.assert_called_once()

    def test_missing_selection_lists_all_four_fields_by_default(
        self, monkeypatch, app_cls_stub, tmp_path
    ) -> None:
        data = tmp_path / "d.csv"
        data.write_text("a\n1\n")
        _run_main(monkeypatch, str(data))
        missing = app_cls_stub.call_args.kwargs["missing_selection"]
        assert set(missing) == {
            "provider",
            "model",
            "secondary_provider",
            "secondary_model",
            "theme",
        }

    def test_missing_path_defaults_to_cwd(self, monkeypatch, app_cls_stub) -> None:
        _run_main(monkeypatch)
        kwargs = app_cls_stub.call_args.kwargs
        assert kwargs["workspace_path"] == str(Path.cwd())
        app_cls_stub.return_value.run.assert_called_once()

    def test_config_file_provides_provider_and_model(
        self, monkeypatch, app_cls_stub, tmp_path
    ) -> None:
        data = tmp_path / "d.csv"
        data.write_text("a\n1\n")
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "provider: openai\n"
            "model: gpt-6.2-sol\n"
            "secondary_provider: openai\n"
            "secondary_model: gpt-6-luna\n"
        )
        _run_main(monkeypatch, str(data), "--config", str(cfg))
        config = app_cls_stub.call_args.kwargs["datasci_config"]
        assert config.provider == Provider.OPENAI
        assert config.model == "gpt-6.2-sol"
        assert config.secondary_model == "gpt-6-luna"
        # Every provider/model field was explicit in the YAML — only theme
        # (which --config never sets) is left for the wizard to ask.
        assert app_cls_stub.call_args.kwargs["missing_selection"] == ["theme"]

    def test_config_file_partial_fields_leave_the_rest_for_the_wizard(
        self, monkeypatch, app_cls_stub, tmp_path
    ) -> None:
        data = tmp_path / "d.csv"
        data.write_text("a\n1\n")
        cfg = tmp_path / "config.yaml"
        cfg.write_text("provider: gemini\nmodel: gemini-4-neon\n")
        _run_main(monkeypatch, str(data), "--config", str(cfg))
        missing = app_cls_stub.call_args.kwargs["missing_selection"]
        assert "provider" not in missing
        assert "model" not in missing
        assert "secondary_provider" in missing
        assert "secondary_model" in missing

    def test_version_flag_exits_cleanly(self, monkeypatch, app_cls_stub, capsys) -> None:
        with pytest.raises(SystemExit) as excinfo:
            _run_main(monkeypatch, "--version")
        assert excinfo.value.code == 0
        assert "OpenDataSci" in capsys.readouterr().out
        app_cls_stub.assert_not_called()
