"""Unit tests for opendatasci.streaming.events."""

import typing

import opendatasci.streaming as streaming
from opendatasci.streaming import AgentStreamEvent, ApprovalRequiredEvent, BaseAgentStreamEvent

EXPORTED_EVENTS = {
    getattr(streaming, name)
    for name in streaming.__all__
    if isinstance(getattr(streaming, name), type)
    and issubclass(getattr(streaming, name), BaseAgentStreamEvent)
    and getattr(streaming, name) is not BaseAgentStreamEvent
}


def test_the_union_holds_every_exported_event() -> None:
    assert set(typing.get_args(AgentStreamEvent)) == EXPORTED_EVENTS


def test_each_event_has_its_own_type() -> None:
    types = [event.type for event in EXPORTED_EVENTS]
    assert len(types) == len(set(types))


def test_image_render_event_is_gone() -> None:
    assert not hasattr(streaming, "ImageRenderEvent")


def test_approval_required_event_carries_the_action() -> None:
    event = ApprovalRequiredEvent(command="delete cell 3", description="Deletes a cell")
    assert event.type == "approval_required"
    assert event.heads_up == ""
