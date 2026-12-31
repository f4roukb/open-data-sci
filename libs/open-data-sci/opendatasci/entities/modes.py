"""Where an agent runs, and what it is doing."""

from enum import StrEnum


class AgentMode(StrEnum):
    """What the main agent is doing, which decides the tools and guidance it gets.

    It is in one mode at a time: execution by default, another once it calls
    ``switch_mode``, until it calls that mode's exit tool. Workers have no modes.
    Where an agent runs is :class:`OpenDataSciMode`.

    Attributes:
        EXECUTION: Doing the work.
        PLAN: Thinking a complex task through.
        SELF_REVIEW: Checking its own work.
        NOTEBOOK: Working in notebooks.
        COMPUTER_USE: Working with the apps on the user's screen.
    """

    EXECUTION = "execution"
    PLAN = "plan"
    SELF_REVIEW = "self_review"
    NOTEBOOK = "notebook"
    COMPUTER_USE = "computer_use"


class OpenDataSciMode(StrEnum):
    """Where an agent runs. A skill can be restricted to some modes
    (``metadata.app-modes``), and a skill store built for a mode offers
    only the skills available in it.

    Attributes:
        DESKTOP: On the user's own machine.
        CLOUD: Served to others.
    """

    # On the user's own machine (the TUI, a script, a notebook): see create_desktop_agent.
    DESKTOP = "desktop"
    # Served to others from a hosted deployment.
    CLOUD = "cloud"
