"""StartupWizardScreen — collects every setup choice, then asks to begin.

One step per screen: theme, provider and models, API keys and the
deep-learning choice, whichever are still needed. The steps are recomputed
from the choices so far (picking a provider decides which API key is asked
for). The last page says everything the setup will do; nothing is installed or
saved until the user picks "Begin setup" there, so quitting part way leaves no
half-done setup.

Keys: Enter moves forward, Shift+Tab goes back a step, Escape quits
OpenDataSci without changing anything. Picking a theme previews it at once.
"""

from typing import Callable

from rich.markup import escape
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from opendatasci._tui.config.config_tree import ConfigLeaf
from opendatasci._tui.screens._wizard_layout import WIZARD_BOX_WIDTH, hints
from opendatasci._tui.style import theme as _theme
from opendatasci._tui.style.theme import active as theme

Steps = Callable[[dict[str, str]], list[tuple[str, ConfigLeaf]]]

_BEGIN = "begin"
_BACK = "back"


def _progress_dots(index: int, total: int) -> str:
    """A "●●○○"-style progress row — filled for the current step and every step before it."""
    return "".join("●" if i <= index else "○" for i in range(total))


class StartupWizardScreen(ModalScreen[None]):
    """Linear picker for the setup's choices, ending on a summary to confirm.

    Args:
        steps: The steps for the choices staged so far, each a title and a leaf.
        staged: The starting values, also for choices no step asks about.
        summary: What the setup will do for the staged choices, one line each.
        on_confirm: Called with the staged values when the user begins setup.
        at_summary: Open on the summary page, e.g. when coming back to it.
    """

    BINDINGS = [
        Binding("escape", "quit", "Quit", show=False),
        Binding("shift+tab", "go_back", "Back", show=False, priority=True),
    ]

    DEFAULT_CSS = f"""
    StartupWizardScreen {{
        align: center middle;
    }}
    StartupWizardScreen > Vertical {{
        width: {WIZARD_BOX_WIDTH};
        height: auto;
        border: round $ods-accent;
        background: $ods-surface;
    }}
    StartupWizardScreen #wizard-title {{
        background: $ods-surface-alt;
        border-bottom: solid $ods-separator;
        padding: 1 3;
    }}
    StartupWizardScreen #wizard-body {{
        padding: 1 3;
    }}
    StartupWizardScreen #wizard-notice {{
        padding: 1 3 0 3;
        height: auto;
    }}
    StartupWizardScreen #wizard-error {{
        padding: 0 3 1 3;
        height: auto;
    }}
    StartupWizardScreen OptionList {{
        height: auto;
        max-height: 14;
        margin-bottom: 1;
    }}
    """

    def __init__(
        self,
        steps: Steps,
        staged: dict[str, str],
        *,
        summary: Callable[[dict[str, str]], list[str]],
        on_confirm: Callable[[dict[str, str]], None],
        at_summary: bool = False,
    ) -> None:
        super().__init__()
        self._steps = steps
        self._staged = dict(staged)
        self._summary = summary
        self._on_confirm = on_confirm
        self._at_summary = at_summary
        self._index = len(steps(self._staged)) if at_summary else 0

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="wizard-title")
            # Why a list couldn't be offered; outside the body, like the error line.
            yield Static(id="wizard-notice")
            yield Vertical(id="wizard-body")
            # Outside the body: the body's old widgets are removed only later.
            yield Static(id="wizard-error")

    def on_mount(self) -> None:
        self._render_page()

    def _render_page(self) -> None:
        steps = self._steps(self._staged)
        self._at_summary = self._index >= len(steps)
        title = "Ready to set up" if self._at_summary else steps[self._index][0]
        chips = [("Enter", "select")]
        if self._index > 0:
            chips.append(("Shift+Tab", "back"))
        chips.append(("Esc", "quit"))
        dots = _progress_dots(self._index, len(steps) + 1)
        self.query_one("#wizard-title", Static).update(
            f"[bold {theme['accent']}]{escape(title)}[/bold {theme['accent']}]"
            f"  [{theme['accent']}]{dots}[/{theme['accent']}]\n\n{hints(*chips)}"
        )
        self._show_error("")
        self._show_notice("")
        body = self.query_one("#wizard-body", Vertical)
        body.remove_children()
        if self._at_summary:
            self._render_summary(body)
        else:
            self._render_step(body, steps[self._index][1])

    def _show_notice(self, notice: str) -> None:
        line = self.query_one("#wizard-notice", Static)
        line.update(f"[{theme['warning']}]{escape(notice)}[/{theme['warning']}]" if notice else "")
        line.display = bool(notice)

    def _show_error(self, error: str) -> None:
        """Show why a value was refused; an empty *error* hides the line."""
        line = self.query_one("#wizard-error", Static)
        line.update(f"[{theme['error']}]{escape(error)}[/{theme['error']}]" if error else "")
        line.display = bool(error)

    def _render_summary(self, body: Vertical) -> None:
        lines = "\n".join(f"• {escape(line)}" for line in self._summary(self._staged))
        body.mount(
            Static(
                f"[{theme['text_primary']}]Setup will:[/{theme['text_primary']}]\n\n{lines}",
            )
        )
        options = [Option("Begin setup", id=_BEGIN)]
        if self._index > 0:
            options.append(Option("Back", id=_BACK))
        option_list = OptionList(*options)
        body.mount(option_list)
        option_list.focus()

    def _render_step(self, body: Vertical, leaf: ConfigLeaf) -> None:
        choices, reason = leaf.options_and_reason(self._staged)
        if not choices:
            if reason is not None:
                back = " (Shift+Tab goes back)" if self._index > 0 else ""
                self._show_notice(f"{reason}, so type it in{back}.")
            text_input = Input(
                value=self._staged.get(leaf.field) or leaf.text_default,
                placeholder=leaf.text_placeholder,
                password=leaf.secret,
            )
            body.mount(text_input)
            text_input.focus()
            return
        current = self._staged.get(leaf.field)
        # Pad every label to the widest one in this step so descriptions
        # start in the same column regardless of how long their label is.
        widest_label = max(len(choice.label) for choice in choices)
        options = []
        for choice in choices:
            label = f"{'●' if choice.value == current else '○'} {choice.label}"
            if choice.description:
                label += " " * (widest_label - len(choice.label))
                label += f"  [dim]{choice.description}[/dim]"
            options.append(Option(label, id=choice.value))
        option_list = OptionList(*options)
        body.mount(option_list)
        option_list.highlighted = next(
            (i for i, choice in enumerate(choices) if choice.value == current), 0
        )
        option_list.focus()

    def _choose(self, value: str) -> None:
        leaf = self._steps(self._staged)[self._index][1]
        self._staged[leaf.field] = value
        if leaf.linked_field and leaf.linked_default is not None:
            self._staged[leaf.linked_field] = leaf.linked_default(value)
        if leaf.field == "theme" and _theme.set_active(value):
            self.app.refresh_css()  # a preview: saved only once setup begins
        self._index += 1
        self._render_page()

    def action_go_back(self) -> None:
        if self._index > 0:
            self._index -= 1
            self._render_page()

    def action_quit(self) -> None:
        self.app.exit()

    @on(OptionList.OptionSelected)
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        choice = event.option.id
        assert choice is not None
        if not self._at_summary:
            self._choose(choice)
        elif choice == _BACK:
            self.action_go_back()
        else:
            # Pop this screen before the callback, which pushes the next one.
            self.dismiss()
            self._on_confirm(self._staged)

    @on(Input.Submitted)
    def _on_text_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = event.value.strip()
        leaf = self._steps(self._staged)[self._index][1]
        if not value:
            if leaf.allow_empty:
                self._choose("")
            return
        error = leaf.validate(value) if leaf.validate is not None else None
        if error is not None:
            # The step stays open to fix the value.
            self._show_error(error)
            return
        self._choose(value)
