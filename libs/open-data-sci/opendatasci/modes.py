"""The agent's modes."""

from enum import StrEnum


class AgentMode(StrEnum):
    """What the main agent is doing, which decides the tools and guidance it gets.

    It is in one mode at a time: execution by default, another once it calls
    ``switch_mode``, until it calls that mode's exit tool. Workers have no modes.
    Where an agent runs is :class:`~opendatasci.configs.OpenDataSciMode`, and
    whether a tool call waits for its result :class:`~opendatasci.tasks.base.RunMode`.

    What each mode has is in :data:`~opendatasci.tools.modes.MODE_SPECS`.
    """

    EXECUTION = "execution"
    PLAN = "plan"
    SELF_REVIEW = "self_review"
    NOTEBOOK = "notebook"
    COMPUTER_USE = "computer_use"
