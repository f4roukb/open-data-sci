"""Unit tests for opendatasci.streaming.events."""

import typing

import pytest
from pydantic import TypeAdapter, ValidationError

import opendatasci.streaming as streaming
from opendatasci.streaming import (
    AgentStreamEvent,
    ApprovalRequiredEvent,
    BaseAgentStreamEvent,
    SubagentEvent,
    ToolCallEvent,
)

EXPORTED_EVENTS = {
    getattr(streaming, name)
    for name in streaming.__all__
    if isinstance(getattr(streaming, name), type)
    and issubclass(getattr(streaming, name), BaseAgentStreamEvent)
    and getattr(streaming, name) is not BaseAgentStreamEvent
}


def _build(event_class: type[BaseAgentStreamEvent]) -> BaseAgentStreamEvent:
    if event_class is SubagentEvent:
        return SubagentEvent(event_type="task_started")
    return event_class()


def test_the_union_holds_every_exported_event() -> None:
    assert set(typing.get_args(AgentStreamEvent)) == EXPORTED_EVENTS


def test_each_event_has_its_own_type() -> None:
    types = [_build(event).type for event in EXPORTED_EVENTS]
    assert all(types)
    assert len(types) == len(set(types))


@pytest.mark.parametrize("event_class", sorted(EXPORTED_EVENTS, key=lambda e: e.__name__))
def test_events_keep_their_type_when_serialised(
    event_class: type[BaseAgentStreamEvent],
) -> None:
    event = _build(event_class)
    assert event.model_dump()["type"] == event.type
    restored = TypeAdapter(AgentStreamEvent).validate_json(event.model_dump_json())
    assert type(restored) is event_class


def test_image_render_event_is_gone() -> None:
    assert not hasattr(streaming, "ImageRenderEvent")


def test_tool_call_arguments_stay_structured_when_serialised() -> None:
    event = ToolCallEvent(tool="execute", args={"command": "ls", "ports": [1, 2]})
    restored = TypeAdapter(AgentStreamEvent).validate_json(event.model_dump_json())
    assert restored == event


def test_subagent_event_takes_only_known_event_types() -> None:
    with pytest.raises(ValidationError):
        SubagentEvent(event_type="task_finished")  # type: ignore[arg-type]


def test_approval_required_event_carries_the_action() -> None:
    event = ApprovalRequiredEvent(command="delete cell 3", description="Deletes a cell")
    assert event.type == "approval_required"
    assert event.heads_up == ""
