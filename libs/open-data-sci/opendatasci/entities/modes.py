"""Where an agent runs, and what it is doing."""

from enum import StrEnum


class AgentMode(StrEnum):
    """What the main agent is doing, which decides the tools and guidance it gets.

    It is in one mode at a time: execution by default, another once it calls
    ``switch_mode``, until it calls that mode's exit tool. Workers have no modes.
    Where an agent runs is :class:`OpenDataSciMode`, and
    whether a tool call waits for its result :class:`~opendatasci.tasks.base.RunMode`.

    What each mode has is in :data:`~opendatasci.tools.modes.MODE_SPECS`.
    """

    EXECUTION = "execution"
    PLAN = "plan"
    SELF_REVIEW = "self_review"
    NOTEBOOK = "notebook"
    COMPUTER_USE = "computer_use"


class OpenDataSciMode(StrEnum):
    """Where an agent runs. A skill can be restricted to some modes
    (``metadata.opendatasci-modes``), and a skill store built for a mode offers
    only the skills available in it."""

    # On the user's own machine (the TUI, a script, a notebook): see create_desktop_agent.
    DESKTOP = "desktop"
    # Served to others from a hosted deployment.
    CLOUD = "cloud"
