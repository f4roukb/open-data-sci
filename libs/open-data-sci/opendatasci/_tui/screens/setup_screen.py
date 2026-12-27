"""SetupScreen — runs the setup the user confirmed at the end of the wizard.

First the sandbox's system packages, then the clipboard tool, then the agent's
Python environment, then ``on_done`` (which saves the choices and starts
OpenDataSci). The sandbox and the environment are required, so a problem with
them never offers to skip: the user can try again or quit. Without the clipboard
tool, only copy and paste may not work, so it can be skipped. Before installing,
it says when another package manager (often automatic updates) is running, since
the install has to wait for it. At any point, Shift+Tab or Escape goes back to the wizard's last
page and Ctrl+D quits; an interrupted environment build is redone the next time.
"""

import logging
import subprocess
from typing import Callable

from rich.markup import escape
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, ProgressBar, Static
from textual.widgets.option_list import Option

from opendatasci._tui import clipboard as system_clipboard
from opendatasci._tui.screens._wizard_layout import (
    BACK_HINT,
    QUIT_HINT,
    WIZARD_BINDINGS,
    WIZARD_BOX_WIDTH,
    hints,
)
from opendatasci._tui.style.theme import active as theme
from opendatasci._utils.system_dependency_utils import (
    build_linux_install_command,
    running_package_managers,
)
from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.sandbox.desktop import (
    build_auto_install_command,
    get_system_dependency_status,
)

logger = logging.getLogger(__name__)

_QUIT = ("quit", "Later")
_SKIP = ("skip", "Skip")


class SetupScreen(ModalScreen[None]):
    """Installs the system packages and builds the Python environment, in order.

    Args:
        install_system_packages: Whether the sandbox's system packages were missing.
        clipboard_package: The clipboard tool's package, when it was missing.
        python_env: The environment to build, or ``None`` when there is none to build.
        on_done: Called once everything is set up.
        on_back: Called when the user goes back to the wizard.
    """

    BINDINGS = [*WIZARD_BINDINGS]

    DEFAULT_CSS = f"""
    SetupScreen {{
        align: center middle;
    }}
    SetupScreen > Vertical {{
        width: {WIZARD_BOX_WIDTH};
        height: auto;
        border: round $ods-accent;
        background: $ods-surface;
    }}
    SetupScreen #setup-title {{
        background: $ods-surface-alt;
        border-bottom: solid $ods-separator;
        padding: 1 3;
    }}
    SetupScreen #setup-body {{
        padding: 1 3;
    }}
    SetupScreen #setup-body Static {{
        margin-bottom: 1;
    }}
    SetupScreen OptionList {{
        height: auto;
        max-height: 6;
    }}
    """

    def __init__(
        self,
        *,
        install_system_packages: bool,
        clipboard_package: str | None = None,
        operating_system: OperatingSystem | None,
        python_env: BasePythonEnv | None,
        on_done: Callable[[], None],
        on_back: Callable[[], None],
    ) -> None:
        super().__init__()
        self._install_system_packages = install_system_packages
        self._clipboard_package = clipboard_package
        self._operating_system = operating_system
        self._python_env = python_env
        self._on_done = on_done
        self._on_back = on_back
        self._install_argv: list[str] | None = None
        self._install_optional = False

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="setup-title")
            yield Vertical(id="setup-body")

    def on_mount(self) -> None:
        self._show_hints(BACK_HINT, QUIT_HINT)
        self._next()

    # ── Steps ─────────────────────────────────────────────────────────────────

    @work(exclusive=True, group="setup-step")
    async def _next(self) -> None:
        """Start the first part of the setup that isn't done yet, or finish."""
        if self._install_system_packages:
            status = get_system_dependency_status(self._operating_system)
            if not status.satisfied:
                self._prepare_install(
                    build_auto_install_command(status.platform),
                    "OpenDataSci needs a few more tools to run safely.",
                    status.manual_install_hint or status.description,
                )
                return
        package = self._clipboard_package
        if (
            package is not None
            and system_clipboard.missing_package(self._operating_system) is not None
        ):
            self._prepare_install(
                build_linux_install_command([package]),
                "Copy and paste need one more tool.",
                package,
                optional=True,
            )
            return
        if self._python_env is not None and not await self._python_env.is_ready():
            self._show_building()
            self._build(self._python_env)
            return
        self.dismiss()
        self._on_done()

    def _prepare_install(
        self, argv: list[str] | None, need: str, manual_hint: str, *, optional: bool = False
    ) -> None:
        """Install with *argv*, or show *manual_hint* when there is no command to run.
        *need* tells the user what is missing; *optional* ones can be skipped."""
        self._install_argv = argv
        self._install_optional = optional
        if argv is None:
            self._show(
                f"{need} Here's what to install, from another terminal:"
                f"\n\n[{theme['accent']}]{escape(manual_hint)}[/{theme['accent']}]",
                [("check", "Done, continue"), *self._leave_options()],
            )
            return
        busy = running_package_managers()
        if busy:
            logger.info("Other package managers are running: %s", busy)
            self._show(
                "Your computer is busy installing something else, usually automatic updates. "
                "We can continue as soon as it's done, typically within a few minutes.",
                [("install", "Continue when it's done"), *self._leave_options()],
            )
            return
        self._install()

    def _leave_options(self) -> list[tuple[str, str]]:
        return [_SKIP, _QUIT] if self._install_optional else [_QUIT]

    @work
    async def _install(self) -> None:
        assert self._install_argv is not None
        try:
            # sudo asks for the password in the terminal, so the app stops until
            # it's done: nothing else runs at setup, and nothing may draw meanwhile.
            with self.app.suspend():
                subprocess.run(self._install_argv, check=True)
        except Exception:
            logger.exception("Installing the system packages failed")
            self._show(
                f"[{theme['error']}]The installation didn't finish."
                f"[/{theme['error']}] Your terminal shows why.",
                [("retry", "Try again"), *self._leave_options()],
            )
        else:
            self._next()

    @work
    async def _build(self, python_env: BasePythonEnv) -> None:
        try:
            await python_env.ensure(on_output=self._show_line)
        except PythonEnvSetupError as exc:
            logger.warning("Python environment setup failed: %s", exc)
            self._show(
                f"[{theme['error']}]We couldn't finish setting up."
                f"[/{theme['error']}]\n\n[{theme['text_muted']}]{escape(str(exc))}"
                f"[/{theme['text_muted']}]\n\nCheck your internet connection and try again.",
                [("retry", "Try again"), _QUIT],
            )
        else:
            self._python_env = None  # built
            self._next()

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _show_hints(self, *chips: tuple[str, str]) -> None:
        self.query_one("#setup-title", Static).update(
            f"[bold {theme['accent']}]Setting up[/bold {theme['accent']}]\n\n{hints(*chips)}"
        )

    def _show(self, message: str, options: list[tuple[str, str]]) -> None:
        self._show_hints(("Enter", "select"), BACK_HINT, QUIT_HINT)
        body = self.query_one("#setup-body", Vertical)
        body.remove_children()
        option_list = OptionList(*(Option(label, id=id_) for id_, label in options))
        body.mount(
            Static(f"[{theme['text_primary']}]{message}[/{theme['text_primary']}]"), option_list
        )
        option_list.focus()

    def _show_building(self) -> None:
        self._show_hints(BACK_HINT, QUIT_HINT)
        body = self.query_one("#setup-body", Vertical)
        body.remove_children()
        body.mount(
            Static(
                f"[{theme['text_primary']}]Getting everything ready. This happens only "
                f"once and can take a few minutes.[/{theme['text_primary']}]"
            ),
            ProgressBar(total=None, show_percentage=False, show_eta=False),
            Static("", id="setup-latest-line"),
        )

    def _show_line(self, line: str) -> None:
        self.query_one("#setup-latest-line", Static).update(
            f"[{theme['text_muted']}]{escape(line.strip())}[/{theme['text_muted']}]"
        )

    # ── Choices ───────────────────────────────────────────────────────────────

    def action_go_back(self) -> None:
        self.dismiss()  # also cancels whatever is running
        self._on_back()

    def action_quit(self) -> None:
        self.app.exit()

    @on(OptionList.OptionSelected)
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        choice = event.option.id
        if choice == "install":
            self._install()
        elif choice in ("check", "retry"):
            self._next()
        elif choice == _SKIP[0]:
            self._clipboard_package = None  # the only part that can be skipped
            self._next()
        elif choice == _QUIT[0]:
            self.app.exit()
