"""Shared layout for the setup screens.

``StartupWizardScreen`` and ``SetupScreen`` run back-to-back before the chat
interface appears, so they share one box width and one style of key hints.
Wide enough that the longest wizard content (the theme picker's aligned
label/description columns) never wraps.
"""

from opendatasci._tui.style.theme import active as theme

WIZARD_BOX_WIDTH = 100


def hint_chip(key: str, label: str) -> str:
    """A small "key + label" hint chip, styled like the footer's key hints."""
    chip_style = f"{theme['text_primary']} on {theme['separator']}"
    return f"[{chip_style}] {key} [/{chip_style}]  [{theme['text_muted']}]{label}[/{theme['text_muted']}]"


def hints(*chips: tuple[str, str]) -> str:
    """A row of hint chips, one per ``(key, label)`` pair."""
    return "    ".join(hint_chip(key, label) for key, label in chips)
