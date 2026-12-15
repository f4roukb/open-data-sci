"""SetupScreen — runs the setup the user confirmed at the end of the wizard.

First the sandbox's system packages, then the agent's Python environment, then
``on_done`` (which saves the choices and starts OpenDataSci). Both are
required, so a problem never offers to skip: the user can try again, go back to
the wizard's last page, or quit. Before installing, it says when another
package manager (often automatic updates) is running, since the install has to
wait for it. Escape quits at any point; an interrupted environment build is
redone on the next launch.
"""

import logging
import subprocess
from typing import Callable

from rich.markup import escape
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, ProgressBar, Static
from textual.widgets.option_list import Option

from opendatasci._tui.screens._wizard_layout import WIZARD_BOX_WIDTH, hints
from opendatasci._tui.style.theme import active as theme
from opendatasci._utils.system_dependency_utils import running_package_managers
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.sandbox.desktop import (
    build_auto_install_command,
    get_system_dependency_status,
)

logger = logging.getLogger(__name__)

_BACK = ("back", "Back")
_QUIT = ("quit", "Quit, and set up later")


class SetupScreen(ModalScreen[None]):
    """Installs the system packages and builds the Python environment, in order.

    Args:
        install_system_packages: Whether the sandbox's system packages were missing.
        python_env: The environment to build, or ``None`` when there is none to build.
        on_done: Called once everything is set up.
        on_back: Called when the user goes back to the wizard.
    """

    BINDINGS = [Binding("escape", "quit", "Quit", show=False)]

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
        python_env: BasePythonEnv | None,
        on_done: Callable[[], None],
        on_back: Callable[[], None],
    ) -> None:
        super().__init__()
        self._install_system_packages = install_system_packages
        self._python_env = python_env
        self._on_done = on_done
        self._on_back = on_back
        self._install_argv: list[str] | None = None

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="setup-title")
            yield Vertical(id="setup-body")

    def on_mount(self) -> None:
        self.query_one("#setup-title", Static).update(
            f"[bold {theme['accent']}]Setting up[/bold {theme['accent']}]\n\n"
            f"{hints(('Enter', 'select'), ('Esc', 'quit'))}"
        )
        self._next()

    # ── Steps ─────────────────────────────────────────────────────────────────

    @work(exclusive=True, group="setup-step")
    async def _next(self) -> None:
        """Start the first part of the setup that isn't done yet, or finish."""
        if self._install_system_packages:
            status = get_system_dependency_status()
            if not status.satisfied:
                self._prepare_install(
                    status.platform, status.description, status.manual_install_hint
                )
                return
        if self._python_env is not None and not await self._python_env.is_ready():
            self._show_building()
            self._build(self._python_env)
            return
        self.dismiss()
        self._on_done()

    def _prepare_install(self, platform: str, description: str, manual_hint: str | None) -> None:
        self._install_argv = build_auto_install_command(platform)
        if self._install_argv is None:
            self._show(
                f"OpenDataSci's sandbox needs {description}. Install it in another terminal:"
                f"\n\n[{theme['accent']}]{escape(manual_hint or 'with your package manager')}"
                f"[/{theme['accent']}]",
                [("check", "I've installed it: check again"), _BACK, _QUIT],
            )
            return
        busy = running_package_managers()
        if busy:
            names = ", ".join(f"{name} (process {pid})" for pid, name in busy)
            self._show(
                f"OpenDataSci's sandbox needs {description}, but your system's package "
                f"manager is busy: {escape(names)}. This is usually automatic updates, "
                f"which finish within a few minutes, and the install has to wait for them.",
                [("install", "Install now, once it's done"), _BACK, _QUIT],
            )
            return
        self._install()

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
                f"[{theme['error']}]Installing the system packages didn't complete."
                f"[/{theme['error']}] Your terminal shows why.",
                [("retry", "Try again"), _BACK, _QUIT],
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
                f"[{theme['error']}]The Python environment could not be set up."
                f"[/{theme['error']}]\n\n[{theme['text_muted']}]{escape(str(exc))}"
                f"[/{theme['text_muted']}]\n\nCheck your internet connection and try again.",
                [("retry", "Try again"), _BACK, _QUIT],
            )
        else:
            self._python_env = None  # built
            self._next()

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _show(self, message: str, options: list[tuple[str, str]]) -> None:
        body = self.query_one("#setup-body", Vertical)
        body.remove_children()
        option_list = OptionList(*(Option(label, id=id_) for id_, label in options))
        body.mount(
            Static(f"[{theme['text_primary']}]{message}[/{theme['text_primary']}]"), option_list
        )
        option_list.focus()

    def _show_building(self) -> None:
        body = self.query_one("#setup-body", Vertical)
        body.remove_children()
        body.mount(
            Static(
                f"[{theme['text_primary']}]Setting up the Python environment. This happens "
                f"once and can take a few minutes.[/{theme['text_primary']}]"
            ),
            ProgressBar(total=None, show_eta=False),
            Static("", id="setup-latest-line"),
        )

    def _show_line(self, line: str) -> None:
        self.query_one("#setup-latest-line", Static).update(
            f"[{theme['text_muted']}]{escape(line.strip())}[/{theme['text_muted']}]"
        )

    # ── Choices ───────────────────────────────────────────────────────────────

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
        elif choice == _BACK[0]:
            self.dismiss()
            self._on_back()
        elif choice == _QUIT[0]:
            self.app.exit()
