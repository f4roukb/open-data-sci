"""Shared layout for the setup screens.

``StartupWizardScreen`` and ``SetupScreen`` run back-to-back before the chat
interface appears, so they share one box width, one style of key hints and the
same keys to go back and to quit.
Wide enough that the longest wizard content (the theme picker's aligned
label/description columns) never wraps.
"""

from textual.binding import Binding

from opendatasci._tui.style.theme import active as theme

WIZARD_BOX_WIDTH = 100

# Priority: a focused input or the screen itself would otherwise take some of
# them (Ctrl+D deletes a character, Shift+Tab moves the focus). ``super+d`` is
# Cmd+D, for the macOS terminals that pass it on.
WIZARD_BINDINGS = [
    Binding("shift+tab,escape", "go_back", "Back", show=False, priority=True),
    Binding("ctrl+d,super+d", "quit", "Quit", show=False, priority=True),
]
BACK_HINT = ("Shift+Tab/Esc", "back")
QUIT_HINT = ("Ctrl+D", "quit")


def hint_chip(key: str, label: str) -> str:
    """A small "key + label" hint chip, styled like the footer's key hints."""
    chip_style = f"{theme['text_primary']} on {theme['separator']}"
    return f"[{chip_style}] {key} [/{chip_style}]  [{theme['text_muted']}]{label}[/{theme['text_muted']}]"


def hints(*chips: tuple[str, str]) -> str:
    """A row of hint chips, one per ``(key, label)`` pair."""
    return "    ".join(hint_chip(key, label) for key, label in chips)
