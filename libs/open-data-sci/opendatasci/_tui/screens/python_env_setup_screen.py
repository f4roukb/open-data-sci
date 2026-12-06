"""PythonEnvSetupScreen -- builds the Python environment the agent's code runs in.

Shown once, before the startup wizard, when the environment doesn't exist yet
(see ``BasePythonEnv.is_ready``). It optionally asks whether to include the
deep-learning frameworks (a large download), then builds the environment with
a progress bar and the installer's latest output line. A failed build can be
retried or skipped: the agent only needs the environment once it runs code, so
this step must never strand the user without a way to continue.
"""

import logging
from typing import Callable

from rich.markup import escape
from textual import on, work
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import OptionList, ProgressBar, Static
from textual.widgets.option_list import Option

from opendatasci._tui.screens._wizard_layout import WIZARD_BOX_WIDTH
from opendatasci._tui.style.theme import active as theme
from opendatasci.configs import OpenDataSciConfig
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError

logger = logging.getLogger(__name__)

_STANDARD = "standard"
_DEEP_LEARNING = "deep-learning"
_RETRY = "retry"
_CONTINUE = "continue"
_DEEP_LEARNING_ENV_VAR = OpenDataSciConfig.model_fields["deep_learning"].alias


class PythonEnvSetupScreen(ModalScreen[None]):
    """One-shot setup of the agent's Python environment, with progress.

    Args:
        create_python_env: Builds the environment for a deep-learning choice.
        deep_learning: The user's existing choice, or ``None`` to ask first.
        on_complete: Called with the final deep-learning choice once the build
            succeeded or the user chose to continue without it.
    """

    DEFAULT_CSS = f"""
    PythonEnvSetupScreen {{
        align: center middle;
    }}
    PythonEnvSetupScreen > Vertical {{
        width: {WIZARD_BOX_WIDTH};
        height: auto;
        border: round $ods-accent;
        background: $ods-surface;
    }}
    PythonEnvSetupScreen #env-title {{
        background: $ods-surface-alt;
        border-bottom: solid $ods-separator;
        padding: 1 3;
    }}
    PythonEnvSetupScreen #env-body {{
        padding: 1 3;
    }}
    PythonEnvSetupScreen #env-body Static {{
        margin-bottom: 1;
    }}
    PythonEnvSetupScreen OptionList {{
        height: auto;
        max-height: 6;
        margin-top: 1;
    }}
    PythonEnvSetupScreen ProgressBar {{
        margin-bottom: 1;
    }}
    """

    def __init__(
        self,
        create_python_env: Callable[[bool], BasePythonEnv],
        *,
        deep_learning: bool | None,
        on_complete: Callable[[bool], None],
    ) -> None:
        super().__init__()
        self._create_python_env = create_python_env
        self._deep_learning = deep_learning
        self._on_complete = on_complete

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="env-title")
            yield Vertical(id="env-body")

    def on_mount(self) -> None:
        self.query_one("#env-title", Static).update(
            f"[bold {theme['accent']}]Python environment[/bold {theme['accent']}]"
        )
        if self._deep_learning is None:
            self._render_choice()
        else:
            self._start_build(self._deep_learning)

    def _cleared_body(self) -> Vertical:
        body = self.query_one("#env-body", Vertical)
        body.remove_children()
        return body

    def _render_choice(self) -> None:
        body = self._cleared_body()
        body.mount(
            Static(
                f"[{theme['text_primary']}]The agent runs its code in a Python environment of "
                f"its own, which OpenDataSci sets up once now: the core data science libraries "
                f"(pandas, scikit-learn, ...).[/{theme['text_primary']}]\n\n"
                f"[{theme['text_muted']}]Deep learning (PyTorch, JAX, ...) adds several "
                f"gigabytes and gives the agent's code access to your GPU. Skip it unless you "
                f"need it; you can turn it on later with {_DEEP_LEARNING_ENV_VAR}=true.[/{theme['text_muted']}]"
            )
        )
        options = OptionList(
            Option("Core libraries only (recommended)", id=_STANDARD),
            Option("Core libraries and deep learning", id=_DEEP_LEARNING),
        )
        body.mount(options)
        options.focus()

    def _render_building(self) -> None:
        body = self._cleared_body()
        body.mount(
            Static(
                f"[{theme['text_primary']}]Setting up the Python environment. This happens "
                f"once and can take a few minutes.[/{theme['text_primary']}]"
            ),
            ProgressBar(total=None, show_eta=False),
            Static("", id="env-latest-line"),
        )

    def _render_failure(self, message: str) -> None:
        body = self._cleared_body()
        body.mount(
            Static(
                f"[{theme['error']}]The environment could not be set up.[/{theme['error']}]\n\n"
                f"[{theme['text_muted']}]{escape(message)}[/{theme['text_muted']}]",
                id="env-error",
            ),
            Static(
                f"[{theme['text_primary']}]Check your internet connection and try again. "
                f"OpenDataSci still starts, but the agent can't run code until the "
                f"environment exists.[/{theme['text_primary']}]"
            ),
        )
        options = OptionList(
            Option("Try again", id=_RETRY),
            Option("Continue anyway", id=_CONTINUE),
        )
        body.mount(options)
        options.focus()

    def _show_line(self, line: str) -> None:
        self.query_one("#env-latest-line", Static).update(
            f"[{theme['text_muted']}]{escape(line.strip())}[/{theme['text_muted']}]"
        )

    def _start_build(self, deep_learning: bool) -> None:
        self._deep_learning = deep_learning
        self._render_building()
        self._build(deep_learning)

    @on(OptionList.OptionSelected)
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        choice = event.option.id
        if choice in (_STANDARD, _DEEP_LEARNING):
            self._start_build(choice == _DEEP_LEARNING)
        elif choice == _RETRY:
            assert self._deep_learning is not None
            self._start_build(self._deep_learning)
        elif choice == _CONTINUE:
            self._finish()

    @work
    async def _build(self, deep_learning: bool) -> None:
        try:
            await self._create_python_env(deep_learning).ensure(on_output=self._show_line)
        except PythonEnvSetupError as exc:
            logger.warning("Python environment setup failed: %s", exc)
            self._render_failure(str(exc))
        else:
            self._finish()

    def _finish(self) -> None:
        assert self._deep_learning is not None
        self.dismiss()
        self._on_complete(self._deep_learning)
