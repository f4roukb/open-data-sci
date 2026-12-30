import argparse
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Awaitable, Callable, Literal
from urllib.parse import urlparse
from urllib.request import url2pathname

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.timer import Timer
from textual.widgets import Footer

from opendatasci._tui import clipboard as system_clipboard
from opendatasci._tui import tips as _tips
from opendatasci._tui.adapter import SubmitAction
from opendatasci._tui.chat.path_links import reveal_in_file_manager
from opendatasci._tui.chat.widgets import (
    ActivityLine,
    AppHeader,
    ChatPane,
    CommandApprovalPrompt,
    CompletionPopup,
    MessageBubble,
    PendingMessageBubble,
    SmartInput,
    TipsBar,
    ToolCallBlock,
    TurnStatusBar,
)
from opendatasci._tui.config.config_tree import (
    ConfigLeaf,
    ConfigNode,
    ConfigOption,
    build_model_leaf,
    build_onboarding_leaf,
    build_provider_leaf,
    build_theme_leaf,
    secondary_like,
)
from opendatasci._tui.config.config_tree import (
    initial_values as build_initial_values,
)
from opendatasci._tui.config.onboarding import (
    SELECTION_FIELDS,
    compute_missing_fields,
    compute_missing_selection_fields,
)
from opendatasci._tui.config.secrets import load_secrets, save_secret_values
from opendatasci._tui.config.settings import load_settings, save_settings_values
from opendatasci._tui.controller import CLIController, updated_config
from opendatasci._tui.screens.config_screen import ConfigScreen
from opendatasci._tui.screens.setup_screen import SetupScreen
from opendatasci._tui.screens.startup_wizard_screen import StartupWizardScreen
from opendatasci._tui.style import theme as _theme
from opendatasci._utils.system_dependency_utils import build_linux_install_command
from opendatasci._utils.version import package_version
from opendatasci.configs import DESKTOP_SETTINGS, ENV_PREFIX, OpenDataSciConfig
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.entities.providers import PROVIDER_SPECS, Provider, RequiredField
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.sandbox.desktop import (
    build_auto_install_command,
    get_system_dependency_status,
)

logger = logging.getLogger(__name__)

_WELCOME = (
    "Welcome to OpenDataSci!\n\n"
    "It looks like this is your first time here, so let's go through a quick setup together. "
    "It should take less than 5 minutes.\n\n"
    "Are you ready?"
)

_DEEP_LEARNING_LEAF = ConfigLeaf(
    field="deep_learning",
    static_options=[
        ConfigOption("false", "No (recommended)", "Covers most data science work"),
        ConfigOption(
            "true",
            "Yes",
            "Adds PyTorch and JAX, a download of several GB",
        ),
    ],
)


def _apply_global_config_fallback(kwargs: dict[str, object], global_cfg: dict[str, object]) -> None:
    """Fill *kwargs* in place from *global_cfg* for fields not set via CLI or env.

    A real environment variable for the field always wins over the persisted
    global config value.
    """
    for field_name, value in global_cfg.items():
        if field_name in kwargs:
            continue
        if field_name in DESKTOP_SETTINGS:
            env_name = ENV_PREFIX + field_name.upper()
        elif field_name in OpenDataSciConfig.model_fields:
            env_name = OpenDataSciConfig.env_name(field_name)
        else:
            continue
        if os.environ.get(env_name):
            continue
        kwargs[field_name] = value


class OpenDataSciApp(App[None]):
    """OpenDataSci — full TUI for AI-powered data science."""

    CSS_PATH = "style/styles.tcss"

    BINDINGS = [
        Binding("ctrl+c", "request_quit", "Stop/Quit"),
        Binding("ctrl+l", "clear_conv", "Clear"),
        Binding("escape", "focus_input", "Focus", show=False),
    ]

    def __init__(
        self,
        workspace_path: str,
        session_id: str,
        datasci_config: OpenDataSciConfig,
        missing_selection: list[str] | None = None,
        create_python_env: Callable[[bool], BasePythonEnv] | None = None,
        show_tool_calls: bool = False,
        first_launch: bool = False,
    ) -> None:
        super().__init__()
        self._initial_datasci_config = datasci_config
        self._operating_system = datasci_config.operating_system
        # Builds the Python environment for a deep-learning choice. ``None``: the
        # app does not manage one (e.g. the sandbox brings its own interpreter).
        self._create_python_env = create_python_env
        self._controller = CLIController(
            ui=self,  # type: ignore[arg-type]
            workspace_path=workspace_path,
            datasci_config=datasci_config,
            session_id=session_id,
            show_tool_calls=show_tool_calls,
        )
        self._missing_selection = missing_selection or []
        self._first_launch = first_launch

    def get_css_variables(self) -> dict[str, str]:
        """Expose the active theme palette as $ods-* CSS variables.

        styles.tcss and widget DEFAULT_CSS reference these instead of color
        literals, so every registered theme restyles the whole app.
        """
        variables = super().get_css_variables()
        variables.update(
            {f"ods-{key.replace('_', '-')}": value for key, value in _theme.active.items()}
        )
        return variables

    def compose(self) -> ComposeResult:
        yield AppHeader(
            version=package_version(),
            workspace=str(Path(self._controller._workspace_path).resolve()),
        )
        with Horizontal(id="main"):
            yield ChatPane()
        yield Footer()

    async def on_mount(self) -> None:
        self._quit_requested = False
        self._quit_timer: Timer | None = None
        self.query_one("#user-input", SmartInput).focus()
        await self._prepare_setup()
        staged = self._initial_staged
        if self._install_packages or self._build_python_env or self._wizard_steps(staged):
            self._open_wizard(staged)
        else:
            self._boot()

    # ── Setup ─────────────────────────────────────────────────────────────────
    #
    # The wizard collects every choice first; only once the user begins setup
    # on its last page are packages installed, the Python environment built
    # and the choices saved, so quitting part way leaves no half-done setup.

    async def _prepare_setup(self) -> None:
        """Work out what the setup has to ask and do."""
        config = self._initial_datasci_config
        self._secrets = load_secrets()
        self._dependency_status = get_system_dependency_status(self._operating_system)
        self._install_packages = (
            self._dependency_status.supported and not self._dependency_status.satisfied
        )
        # Installed along with the rest of the setup, but no reason by itself to
        # set up: without it, only copy and paste may not work.
        self._clipboard_package = system_clipboard.missing_package(self._operating_system)
        self._build_python_env = (
            self._create_python_env is not None
            and not await self._create_python_env(config.desktop.deep_learning).is_ready()
        )
        # Ask only when the user never chose (config file, env var or saved setting).
        self._ask_deep_learning = (
            self._build_python_env and "deep_learning" not in config.desktop.model_fields_set
        )
        staged = build_initial_values(config, _theme.active_name)
        staged["deep_learning"] = "true" if config.desktop.deep_learning else "false"
        # Offer the main provider for small tasks too: the user has access to it.
        self._secondary_follows = {"secondary_provider", "secondary_model"} <= set(
            self._missing_selection
        )
        if self._secondary_follows:
            staged |= secondary_like(staged, staged["provider"])
        self._initial_staged = staged

    def _open_wizard(self, staged: dict[str, str], *, at_summary: bool = False) -> None:
        self.push_screen(
            StartupWizardScreen(
                self._wizard_steps,
                staged,
                summary=self._setup_summary(),
                welcome=_WELCOME if self._first_launch else None,
                on_confirm=self._on_setup_confirmed,
                at_summary=at_summary,
            )
        )

    def _credential_fields(self, staged: dict[str, str]) -> list[RequiredField]:
        """The API keys and settings the chosen providers need that aren't known yet."""
        providers = [Provider(staged["provider"]), Provider(staged["secondary_provider"])]
        return compute_missing_fields(providers, {}, self._secrets)

    def _wizard_steps(self, staged: dict[str, str]) -> list[tuple[str, list[ConfigLeaf]]]:
        """The theme, whichever provider/model choices weren't already made (see
        ``compute_missing_selection_fields``), and what the chosen providers need.
        A provider's settings come before its model, which its server may list; those
        to type in share a page."""
        missing = self._missing_selection
        asked: set[str] = set()

        def settings_of(provider_field: str) -> list[tuple[str, list[ConfigLeaf]]]:
            fields = [
                field
                for field in compute_missing_fields(
                    [Provider(staged[provider_field])], {}, self._secrets
                )
                if field.field not in asked
            ]
            asked.update(field.field for field in fields)
            steps = [
                (f"Choose your {field.label}", [build_onboarding_leaf(field)])
                for field in fields
                if field.choices
            ]
            typed = [field for field in fields if not field.choices]
            if typed:
                label = PROVIDER_SPECS[Provider(staged[provider_field])].label
                what = typed[0].label if len(typed) == 1 else f"{label} details"
                steps.append((f"Enter your {what}", [build_onboarding_leaf(f) for f in typed]))
            return steps

        steps: list[tuple[str, list[ConfigLeaf]]] = []
        if "theme" in missing:
            steps.append(("Choose a theme", [build_theme_leaf()]))
        if "provider" in missing:
            leaf = build_provider_leaf(
                "provider", "model", secondary_follows=self._secondary_follows
            )
            steps.append(("Choose your AI provider", [leaf]))
        steps += settings_of("provider")
        if "model" in missing:
            steps.append(("Choose a model", [build_model_leaf("model", "provider")]))
        if "secondary_provider" in missing:
            steps.append(
                (
                    "Choose a provider for small tasks",
                    [build_provider_leaf("secondary_provider", "secondary_model")],
                )
            )
        steps += settings_of("secondary_provider")
        if "secondary_model" in missing:
            steps.append(
                (
                    "Choose a model for small tasks",
                    [build_model_leaf("secondary_model", "secondary_provider")],
                )
            )
        if self._ask_deep_learning:
            steps.append(("Will you use deep learning?", [_DEEP_LEARNING_LEAF]))
        return steps

    def _choices_to_save(self, staged: dict[str, str]) -> tuple[dict[str, object], dict[str, str]]:
        """The settings and the secrets the wizard asked for, as they will be saved."""
        secret_fields = {field.field: field for field in self._credential_fields(staged)}
        settings: dict[str, object] = {}
        secrets: dict[str, str] = {}
        for leaf in (leaf for _prompt, leaves in self._wizard_steps(staged) for leaf in leaves):
            if leaf.field in secret_fields:
                if staged[leaf.field] or not secret_fields[leaf.field].optional:
                    secrets[leaf.field] = staged[leaf.field]
            elif leaf.field == "deep_learning":
                settings[leaf.field] = staged[leaf.field] == "true"
            else:
                settings[leaf.field] = staged[leaf.field]
        return settings, secrets

    def _setup_summary(self) -> str:
        """A short, friendly word on what happens next, for the wizard's last page.

        Only what the user will notice: the wait, a password prompt and something
        to do by hand. The details are in the README.
        """
        commands = []
        if self._install_packages:
            commands.append(build_auto_install_command(self._dependency_status.platform))
        if self._clipboard_package is not None:
            commands.append(build_linux_install_command([self._clipboard_package]))

        sentences = ["That's all we need!"]
        if commands or self._build_python_env:
            sentences.append("We'll set everything up for you, which can take a few minutes.")
        if any(argv is not None and argv[0] == "sudo" for argv in commands):
            sentences.append("You may be asked for your password.")
        if None in commands:
            sentences.append("We'll show you how to install one part yourself.")
        return " ".join(sentences)

    def _on_setup_confirmed(self, staged: dict[str, str]) -> None:
        python_env = None
        if self._build_python_env:
            assert self._create_python_env is not None
            python_env = self._create_python_env(staged["deep_learning"] == "true")
        self.push_screen(
            SetupScreen(
                install_system_packages=self._install_packages,
                clipboard_package=self._clipboard_package,
                operating_system=self._operating_system,
                python_env=python_env,
                on_done=lambda: self._finish_setup(staged),
                on_back=lambda: self._back_to_wizard(staged),
            )
        )

    def _back_to_wizard(self, staged: dict[str, str]) -> None:
        self._open_wizard(staged, at_summary=True)

    def _finish_setup(self, staged: dict[str, str]) -> None:
        """Save and apply the choices, once everything is set up, then start."""
        settings, secrets = self._choices_to_save(staged)
        if settings:
            save_settings_values(settings)
        if secrets:
            save_secret_values(secrets)
        if _theme.set_active(staged["theme"]):
            self.refresh_css()
        self._controller.apply_config_updates(
            {**{field: staged[field] for field in SELECTION_FIELDS}, **secrets}
        )
        if "deep_learning" in settings:
            self._controller.set_deep_learning(staged["deep_learning"] == "true")
        self.query_one("#user-input", SmartInput).focus()
        self._boot()

    async def on_unmount(self) -> None:
        await self._controller.close()

    # ── UIAdapter implementation ──────────────────────────────────────────────

    def add_message(self, role: str, content: str = "") -> MessageBubble:
        return self.query_one(ChatPane).add_message(role, content)

    def add_divider(self) -> None:
        self.query_one(ChatPane).add_divider()

    def add_turn_status_bar(self) -> TurnStatusBar:
        return self.query_one(ChatPane).add_turn_status_bar()

    def clear_turn_status(self) -> None:
        self.query_one(ChatPane).clear_turn_status()

    def add_pending_message(self, text: str) -> PendingMessageBubble:
        return self.query_one(ChatPane).add_pending_message(text)

    def add_ephemeral_block(self, communication: str, label: str, summary: str) -> ToolCallBlock:
        return self.query_one(ChatPane).add_ephemeral_block(communication, label, summary)

    def add_task_block(self, communication: str, task_summaries: list[str]) -> ToolCallBlock:
        return self.query_one(ChatPane).add_task_block(communication, task_summaries)

    def add_activity(self, label: str) -> ActivityLine:
        return self.query_one(ChatPane).add_activity(label)

    def clear_messages(self) -> None:
        self.query_one(ChatPane).clear_messages()

    def set_workspace(self, name: str) -> None:
        self.query_one(AppHeader).set_workspace(name)

    def set_workspace_root(self, path: Path) -> None:
        self.query_one(ChatPane).workspace_root = path

    def open_url(self, url: str, *, new_tab: bool = True) -> None:
        """Reveal ``file:`` links in the file manager; open the others in the browser."""
        if url.startswith("file:"):
            self._reveal(Path(url2pathname(urlparse(url).path)))
        else:
            super().open_url(url, new_tab=new_tab)

    @work(thread=True, exit_on_error=False)
    def _reveal(self, path: Path) -> None:
        try:
            reveal_in_file_manager(path, self._operating_system)
        except OSError as exc:
            self.call_from_thread(
                self.notify, f"Couldn't open the file manager: {exc}", severity="error"
            )

    def set_background_tasks(self, description: str) -> None:
        self.query_one(AppHeader).set_background_tasks(description)

    def show_workspace_panel(self, files: list[str]) -> None:
        self.query_one(ChatPane).show_workspace_panel(files)

    def show_approval_prompt(self, command: str, description: str, heads_up: str) -> None:
        self.query_one(ChatPane).show_approval_prompt(command, description, heads_up)

    def show_attachment(self, label: str) -> None:
        self.query_one(ChatPane).show_attachment(label)

    def hide_attachment(self) -> None:
        self.query_one(ChatPane).hide_attachment()

    def open_config_panel(
        self,
        root: ConfigNode,
        initial_values: dict[str, str],
        start_path: list[str],
        on_apply: Callable[[dict[str, str], list[MCPServerSpec] | None], Awaitable[str | None]],
        initial_mcp_servers: list[MCPServerSpec] | None = None,
    ) -> None:
        self.push_screen(
            ConfigScreen(root, initial_values, start_path, on_apply, initial_mcp_servers)
        )

    def refresh_theme(self) -> None:
        """Recompute $ods-* CSS variables from the (just-switched) active palette."""
        self.refresh_css()

    def refresh_tips(self) -> None:
        """Re-render the footer tips bar after tips.set_enabled() flips it."""
        self.query_one(TipsBar).apply_settings()

    def show_notice(self, text: str, *, warning: bool = False) -> None:
        severity: Literal["warning", "information"] = "warning" if warning else "information"
        self.notify(text, severity=severity, timeout=8, markup=False)

    def stop_agent(self) -> None:
        self.workers.cancel_group(self, "agent")

    def set_input_placeholder(self, text: str) -> None:
        self.query_one("#user-input", SmartInput).placeholder = text

    def add_input_class(self, cls: str) -> None:
        self.query_one("#user-input", SmartInput).add_class(cls)

    def remove_input_class(self, cls: str) -> None:
        self.query_one("#user-input", SmartInput).remove_class(cls)

    def set_input_value(self, value: str, cursor: int | None = None) -> None:
        inp = self.query_one("#user-input", SmartInput)
        inp.value = value
        if cursor is not None:
            inp.cursor_position = cursor

    def show_completion(self, matches: list[str], selected: int) -> None:
        self.query_one(CompletionPopup).show_matches(matches, selected)

    def hide_completion(self) -> None:
        self.query_one(CompletionPopup).hide()

    # ── Event handlers ────────────────────────────────────────────────────────

    def copy_to_clipboard(self, text: str) -> None:
        """Copy through the terminal and through the desktop's clipboard tool too,
        since some terminals (GNOME's, built on VTE) ignore the terminal's way."""
        super().copy_to_clipboard(text)
        if system_clipboard.copy(text, self._operating_system):
            self.notify("Copied", timeout=2)
        elif package := system_clipboard.missing_package(self._operating_system):
            self.notify(
                f"Copied, if your terminal allows it. Install {package} to be sure it does.",
                severity="warning",
                timeout=6,
            )

    @property
    def clipboard(self) -> str:
        """What Ctrl+V pastes: the system clipboard, else what was last copied here."""
        pasted = system_clipboard.paste(self._operating_system)
        return self._clipboard if pasted is None else pasted

    def on_text_selected(self, event: events.TextSelected) -> None:
        """Copy text selected with the mouse once the button is released."""
        selected = self.screen.get_selected_text()
        if selected:
            self.copy_to_clipboard(selected)

    @on(SmartInput.Pasted)
    def on_paste_attachment(self, event: SmartInput.Pasted) -> None:
        self._controller.on_paste(event._text)

    @on(SmartInput.Changed, "#user-input")
    def on_input_changed(self, event: SmartInput.Changed) -> None:
        self._controller.on_input_changed(event.text_area.text)

    @on(SmartInput.Submitted)
    async def on_submit(self, event: SmartInput.Submitted) -> None:
        if self._controller.accept_completion():
            # A completion popup was active: Enter confirms the selection
            # (already written into the input text) instead of sending it.
            return
        raw = event.value.strip()
        if raw:
            self.query_one("#user-input", SmartInput).push_history(raw)
        self.query_one("#user-input", SmartInput).value = ""
        action, query = await self._controller.on_submit(raw)
        if action is SubmitAction.RUN:
            self._run_agent(query)
        elif action is SubmitAction.RESUME_INPUT:
            self._resume_with_input(query)
        elif action is SubmitAction.COMPACT:
            self._compact(query)
        elif action is SubmitAction.QUIT:
            self.exit()
        elif self._controller.awaiting_approval:
            self.query_one(ChatPane).focus_approval_prompt()

    @on(CommandApprovalPrompt.Decision)
    async def on_approval_decision(self, event: CommandApprovalPrompt.Decision) -> None:
        self.query_one("#user-input", SmartInput).focus()
        self._resume_with_approval(event.approved)

    @on(SmartInput.VerticalMove)
    def on_input_vertical_move(self, event: SmartInput.VerticalMove) -> None:
        inp = self.query_one("#user-input", SmartInput)
        if self._controller.has_completion_matches:
            self._controller.cycle_completion(inp.value, direction=event.direction)
        elif not inp.move_cursor_row(event.direction):
            self._controller.suppress_next_input_change()  # value update fires SmartInput.Changed
            if not inp.navigate_history(event.direction):
                self._controller.cancel_input_change_suppression()

    # ── @work wrappers ────────────────────────────────────────────────────────

    @work
    async def _boot(self) -> None:
        await self._controller.boot()

    @work(exclusive=True, group="agent", exit_on_error=False)
    async def _run_agent(self, query: str) -> None:
        await self._controller.run_agent(query)

    @work(exclusive=True, group="agent", exit_on_error=False)
    async def _resume_with_input(self, answer: str) -> None:
        await self._controller.resume_with_input(answer)

    @work(exclusive=True, group="agent", exit_on_error=False)
    async def _resume_with_approval(self, approved: bool) -> None:
        await self._controller.resume_with_approval(approved)

    @work(exclusive=True, group="agent", exit_on_error=False)
    async def _send_queued(self) -> None:
        await self._controller.send_queued()

    @work(exclusive=True, group="agent", exit_on_error=False)
    async def _compact(self, instructions: str) -> None:
        await self._controller.compact(instructions)

    # ── Action handlers ───────────────────────────────────────────────────────

    async def action_quit(self) -> None:
        self.exit()

    async def action_request_quit(self) -> None:
        if self._controller.agent_running:
            # While a turn is running, Ctrl+C means "stop the agent" (same as
            # /stop). Quitting remains a deliberate double-press while idle.
            await self._stop_agent()
            return
        if self._quit_requested:
            self.exit()
            return
        self._quit_requested = True
        self.notify("Press Ctrl+C again to quit", severity="warning", timeout=3)
        if self._quit_timer is not None:
            self._quit_timer.stop()
        self._quit_timer = self.set_timer(3, self._reset_quit_request)

    async def _stop_agent(self) -> None:
        await self._controller.stop_agent()
        self._send_queued()

    def _reset_quit_request(self) -> None:
        self._quit_requested = False
        self._quit_timer = None

    async def action_clear_conv(self) -> None:
        await self._controller.clear_conv()

    async def action_focus_input(self) -> None:
        had_completion = self._controller.has_completion_matches
        had_paste = self._controller.has_paste_attachment
        self._controller.hide_completion()
        self._controller.clear_paste_attachment()
        if self._controller.awaiting_choice:
            resume_input = await self._controller.cancel_choice()
            if resume_input is not None:
                self._resume_with_input(resume_input)
        elif not had_completion and not had_paste and self._controller.agent_running:
            # A bare Esc during a turn stops the agent, mirroring Ctrl+C.
            await self._stop_agent()
        self.query_one("#user-input", SmartInput).focus()

    @on(SmartInput.TabComplete)
    def on_smart_input_tab_complete(self, event: SmartInput.TabComplete) -> None:
        inp = self.query_one("#user-input", SmartInput)
        if self._controller.cycle_completion(inp.value, direction=event._direction):
            return
        if self._controller.awaiting_approval:
            self.query_one(ChatPane).focus_approval_prompt()
        else:
            self.action_focus_next()


def _load_yaml_dict(path: str) -> dict[str, object]:
    """Raw contents of a --config YAML file, used only to detect which fields
    it sets explicitly (OpenDataSciConfig.from_yaml doesn't expose that)."""
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data if isinstance(data, dict) else {}


def _config_problems(exc: Exception) -> str:
    """What is wrong with the configuration, on one line."""
    if not isinstance(exc, ValidationError):
        return " ".join(str(exc).split())
    problems = []
    for error in exc.errors():
        name = ".".join(str(part) for part in error["loc"])
        if error["type"] == "extra_forbidden" and len(error["loc"]) == 1:
            # Unknown names in a --config file are only ignored: this one is from .env.
            problems.append(f"{ENV_PREFIX}{name.upper()} in .env is not a setting")
        else:
            problems.append(f"{name}: {error['msg']}" if name else error["msg"])
    return "; ".join(problems)


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="OpenDataSci — AI-powered data analytics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  opendatasci data.xlsx
  opendatasci ./data_folder
  opendatasci data.csv --config path/to/datasci_config.yaml
        """,
    )
    parser.add_argument(
        "workspace_or_file",
        nargs="?",
        default=None,
        help="Data file or directory containing data files to work with",
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help=(
            "Path to a YAML file containing OpenDataSciConfig fields. Provider/model "
            "fields it sets are used as-is; anything it doesn't set (including theme, "
            "which it never sets) is picked interactively on startup."
        ),
    )
    parser.add_argument("--version", action="version", version=f"OpenDataSci {package_version()}")
    args = parser.parse_args()

    workspace_or_file = args.workspace_or_file or str(Path.cwd())
    secrets = load_secrets()
    settings = load_settings()

    if "theme" in settings:
        _theme.set_active(settings["theme"])
    if "tips" in settings:
        _tips.set_enabled(settings["tips"] == "on")

    if args.config:
        try:
            datasci_config = OpenDataSciConfig.from_yaml(args.config)
        except OSError as exc:
            sys.exit(f"Can't read the config file {args.config}: {exc.strerror}")
        except (ValueError, yaml.YAMLError) as exc:
            sys.exit(f"Invalid config file {args.config}: {_config_problems(exc)}")
        yaml_data = _load_yaml_dict(args.config)
    else:
        try:
            datasci_config = OpenDataSciConfig()
        except ValueError as exc:
            sys.exit(f"Invalid configuration: {_config_problems(exc)}")
        yaml_data = {}

    # Saved settings fill in only what the --config file leaves unset.
    desktop_data = yaml_data.get("desktop")
    in_file = set(yaml_data)
    if isinstance(desktop_data, dict):
        in_file |= {name for name, field in DESKTOP_SETTINGS.items() if field in desktop_data}
    saved = {k: v for k, v in {**secrets, **settings}.items() if k not in in_file}
    overrides: dict[str, object] = {}
    _apply_global_config_fallback(overrides, saved)
    datasci_config, error = updated_config(datasci_config, overrides)
    if error is not None:
        logger.warning("Dropping invalid persisted config value: %s", error)

    missing_selection = compute_missing_selection_fields(yaml_data, settings)
    if "theme" not in settings:
        missing_selection.append("theme")
    session_id = uuid.uuid4().hex

    OpenDataSciApp(
        workspace_path=workspace_or_file,
        session_id=session_id,
        datasci_config=datasci_config,
        missing_selection=missing_selection,
        create_python_env=lambda deep_learning: create_desktop_python_env(
            deep_learning=deep_learning, operating_system=datasci_config.operating_system
        ),
        show_tool_calls=settings.get("show_tool_calls") is True,
        # Not whether ~/.opendatasci exists: a sandbox's cache or an interrupted
        # setup creates it too, and only a finished setup saves settings.
        first_launch=not settings,
    ).run()


if __name__ == "__main__":
    main()
