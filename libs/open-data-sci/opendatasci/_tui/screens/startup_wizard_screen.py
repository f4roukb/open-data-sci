"""StartupWizardScreen — collects every setup choice, then asks to begin.

A welcome on the first launch, then one step per screen: theme, provider and models, the provider's settings (URL
and API key together) and the deep-learning choice, whichever are still needed. The steps are recomputed
from the choices so far (picking a provider decides which API key is asked
for). The last page says in a few words what happens next; nothing is installed or
saved until the user picks "Begin setup" there, so quitting part way leaves no
half-done setup.

Keys: Enter moves forward, Shift+Tab goes back a field or a step, Escape quits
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

from opendatasci._tui.config.config_tree import ConfigLeaf, stage
from opendatasci._tui.screens._wizard_layout import WIZARD_BOX_WIDTH, hints
from opendatasci._tui.style import theme as _theme
from opendatasci._tui.style.theme import active as theme

# Each step says what to do and has one leaf to pick from a list, or the leaves to
# type in on one page.
Steps = Callable[[dict[str, str]], list[tuple[str, list[ConfigLeaf]]]]

_START = "start"
_LATER = "later"
_BEGIN = "begin"
_BACK = "back"


def _progress_dots(index: int, total: int) -> str:
    """A "●●○○"-style progress row — filled for the current step and every step before it."""
    return "".join("●" if i <= index else "○" for i in range(total))


class StartupWizardScreen(ModalScreen[None]):
    """Linear picker for the setup's choices, ending on a summary to confirm.

    Args:
        steps: The steps for the choices staged so far, each what to do and its leaves.
        staged: The starting values, also for choices no step asks about.
        summary: What to tell the user before the setup begins.
        welcome: What to greet the user with on a page of its own, before the steps.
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
    StartupWizardScreen #wizard-prompt {{
        color: $ods-text-primary;
        padding: 1 3 0 3;
    }}
    StartupWizardScreen #wizard-body {{
        height: auto;
        padding: 1 3;
    }}
    StartupWizardScreen .wizard-label {{
        padding: 0 1;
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
        summary: str,
        welcome: str | None = None,
        on_confirm: Callable[[dict[str, str]], None],
        at_summary: bool = False,
    ) -> None:
        super().__init__()
        self._steps = steps
        self._staged = dict(staged)
        self._summary = summary
        self._on_confirm = on_confirm
        self._at_summary = at_summary
        self._welcome = welcome
        self._first_index = 0 if welcome is None else -1  # the welcome comes before step 0
        self._index = len(steps(self._staged)) if at_summary else self._first_index
        self._inputs: list[Input] = []  # the current page's, one per leaf

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="wizard-title")
            yield Static(id="wizard-prompt")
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
        if self._index < 0:
            prompt = self._welcome or ""
        else:
            prompt = self._summary if self._at_summary else steps[self._index][0]
        chips = [("Enter", "continue")]
        if self._index > self._first_index:
            chips.append(("Shift+Tab", "back"))
        chips.append(("Esc", "quit"))
        dots = _progress_dots(self._index, len(steps) + 1)
        self.query_one("#wizard-title", Static).update(
            f"[bold {theme['accent']}]OpenDataSci setup[/bold {theme['accent']}]"
            f"  [{theme['accent']}]{dots}[/{theme['accent']}]\n\n{hints(*chips)}"
        )
        self.query_one("#wizard-prompt", Static).update(escape(prompt))
        self._show_error("")
        self._show_notice("")
        self._inputs = []
        body = self.query_one("#wizard-body", Vertical)
        body.remove_children()
        if self._index < 0:
            self._render_menu(
                body, [Option("Yes, let's go", id=_START), Option("Later", id=_LATER)]
            )
        elif self._at_summary:
            options = [Option("Begin setup", id=_BEGIN)]
            if self._index > self._first_index:
                options.append(Option("Back", id=_BACK))
            self._render_menu(body, options)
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

    def _render_menu(self, body: Vertical, options: list[Option]) -> None:
        option_list = OptionList(*options)
        body.mount(option_list)
        option_list.focus()

    def _render_step(self, body: Vertical, leaves: list[ConfigLeaf]) -> None:
        if len(leaves) > 1:
            self._render_inputs(body, leaves)
            return
        leaf = leaves[0]
        choices, reason = leaf.options_and_reason(self._staged)
        if not choices:
            if reason is not None:
                back = ", or press Shift+Tab to go back" if self._index > self._first_index else ""
                self._show_notice(f"{reason}. Type the name yourself{back}.")
            self._render_inputs(body, leaves)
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

    def _render_inputs(self, body: Vertical, leaves: list[ConfigLeaf]) -> None:
        """One text input per leaf, each under its label when there are several."""
        for leaf in leaves:
            text_input = Input(
                value=self._staged.get(leaf.field) or leaf.text_default,
                placeholder="" if len(leaves) > 1 else leaf.text_placeholder,
                password=leaf.secret,
            )
            if len(leaves) > 1:
                body.mount(Static(escape(leaf.text_placeholder), classes="wizard-label"))
            body.mount(text_input)
            self._inputs.append(text_input)
        self._inputs[0].focus()

    def _choose(self, value: str) -> None:
        leaf = self._steps(self._staged)[self._index][1][0]
        stage(leaf, self._staged, value)
        if leaf.field == "theme" and _theme.set_active(value):
            self.app.refresh_css()  # a preview: saved only once setup begins
        self._index += 1
        self._render_page()

    def action_go_back(self) -> None:
        field = next((i for i, text_input in enumerate(self._inputs) if text_input.has_focus), 0)
        if field > 0:
            self._inputs[field - 1].focus()
        elif self._index > self._first_index:
            self._index -= 1
            self._render_page()

    def action_quit(self) -> None:
        self.app.exit()

    @on(OptionList.OptionSelected)
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        choice = event.option.id
        assert choice is not None
        if self._index < 0:
            if choice == _LATER:
                self.action_quit()
                return
            self._index = 0
            self._render_page()
        elif not self._at_summary:
            self._choose(choice)
        elif choice == _BACK:
            self.action_go_back()
        else:
            # Pop this screen before the callback, which pushes the next one.
            self.dismiss()
            self._on_confirm(self._staged)

    @on(Input.Submitted)
    def _on_text_submitted(self, event: Input.Submitted) -> None:
        """Move on to the next input, or past the page from its last one."""
        event.stop()
        if event.input not in self._inputs:
            return  # from the page before
        leaves = self._steps(self._staged)[self._index][1]
        submitted = self._inputs.index(event.input)
        # Those before it too: Tab or the mouse may have left them unchecked.
        for leaf, text_input in zip(leaves[: submitted + 1], self._inputs):
            error = self._refusal(leaf, text_input.value.strip())
            if error is not None:
                self._show_error(error)
                text_input.focus()
                return
        self._show_error("")
        if submitted + 1 < len(self._inputs):
            self._inputs[submitted + 1].focus()
            return
        for leaf, text_input in zip(leaves, self._inputs):
            stage(leaf, self._staged, text_input.value.strip())
        self._index += 1
        self._render_page()

    @staticmethod
    def _refusal(leaf: ConfigLeaf, value: str) -> str | None:
        """Why *value* can't be accepted for *leaf*, or ``None`` when it can."""
        if not value:
            return None if leaf.allow_empty else "Please fill this in to continue"
        return leaf.validate(value) if leaf.validate is not None else None
