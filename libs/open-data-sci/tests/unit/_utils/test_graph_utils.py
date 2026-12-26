"""Unit tests for opendatasci._utils.graph_utils."""

from langgraph.types import Interrupt, PregelTask, StateSnapshot

from opendatasci._utils.graph_utils import next_interrupt


def _snapshot(*task_interrupts: tuple[Interrupt, ...]) -> StateSnapshot:
    tasks = tuple(
        PregelTask(id=str(i), name=f"task_{i}", path=(), interrupts=interrupts)
        for i, interrupts in enumerate(task_interrupts)
    )
    return StateSnapshot(
        values={},
        next=(),
        config={"configurable": {}},
        metadata=None,
        created_at=None,
        parent_config=None,
        tasks=tasks,
        interrupts=(),
    )


def _interrupt(value: str = "question") -> Interrupt:
    return Interrupt(value=value)


class TestNextInterrupt:
    def test_none_without_a_pending_one(self) -> None:
        assert next_interrupt(_snapshot()) is None
        assert next_interrupt(_snapshot((), ())) is None

    def test_the_first_even_if_an_earlier_task_has_none(self) -> None:
        first = _interrupt("q1")
        assert next_interrupt(_snapshot((), (first,), (_interrupt("q2"),))) is first
