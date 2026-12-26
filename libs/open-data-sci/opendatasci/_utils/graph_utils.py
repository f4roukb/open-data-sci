"""LangGraph graph and state utilities."""

from langgraph.types import Interrupt, StateSnapshot


def next_interrupt(state: StateSnapshot) -> Interrupt | None:
    """The interrupt of *state* to answer next, if any: the first pending one."""
    return next((intr for task in state.tasks for intr in task.interrupts), None)
