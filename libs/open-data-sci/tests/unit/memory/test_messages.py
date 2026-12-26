"""Unit tests for opendatasci.memory.messages typed subtypes."""

from datetime import datetime, timezone
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from opendatasci._utils.datetime_utils import to_local_timezone
from opendatasci._utils.message_utils import get_message_text_content, to_text_content_blocks
from opendatasci._utils.mixins import RenderableMessageMixin
from opendatasci.memory.messages import (
    AgentMessage,
    AgentToAgentMessage,
    CompactionMessage,
    MessageOrigin,
    PlanMessage,
    SkillMessage,
    SummaryMessage,
    TaskMessage,
    ToolOutputMessage,
    UserMessage,
    is_user_message,
)
from opendatasci.skills.base import Skill, SkillFile

_TS = datetime(2024, 6, 1, tzinfo=timezone.utc)


# Each human message class, with what it needs beyond its content.
_HUMAN_MESSAGES: list[tuple[type[HumanMessage], dict[str, Any]]] = [
    (UserMessage, {}),
    (CompactionMessage, {}),
    (AgentToAgentMessage, {}),
    (TaskMessage, {}),
    (ToolOutputMessage, {}),
    (SkillMessage, {"skill": "alpha"}),
    (PlanMessage, {}),
    (SummaryMessage, {"turn_start_timestamp": _TS, "turn_end_timestamp": _TS}),
]


@pytest.mark.parametrize(("cls", "extra"), _HUMAN_MESSAGES)
def test_rejects_content_blocks_without_a_type(cls: type[HumanMessage], extra: dict) -> None:
    with pytest.raises(ValidationError, match="content-block"):
        cls(content=[{"text": "hi"}], **extra)


@pytest.mark.parametrize(
    ("cls", "extra"), [(c, e) for c, e in _HUMAN_MESSAGES if c is not SummaryMessage]
)
def test_render_puts_its_origin_and_timestamp_first(cls: type[HumanMessage], extra: dict) -> None:
    content = [{"type": "text", "text": "hi"}]
    msg = cls(content=content, created_at=_TS, **extra)
    tag = (
        f"<message_metadata><origin>{msg.origin}</origin>"
        f"<timestamp>{to_local_timezone(_TS).isoformat()}</timestamp></message_metadata>"
    )
    rendered = msg.render()
    assert type(rendered) is cls
    assert rendered.content == [{"type": "text", "text": tag}, *content]


class TestUserMessage:
    def test_is_subtype_of_human_message(self) -> None:
        assert isinstance(UserMessage(content=to_text_content_blocks("hi")), HumanMessage)

    def test_is_renderable(self) -> None:
        assert isinstance(UserMessage(content=to_text_content_blocks("hi")), RenderableMessageMixin)

    def test_is_user_message(self) -> None:
        assert is_user_message(UserMessage(content=to_text_content_blocks("hi")))

    def test_render_returns_user_message(self) -> None:
        msg = UserMessage(content=to_text_content_blocks("hi"), created_at=_TS)
        assert isinstance(msg.render(), UserMessage)

    def test_render_includes_user_origin_tag(self) -> None:
        msg = UserMessage(content=to_text_content_blocks("hi"), created_at=_TS)
        assert "<origin>user</origin>" in get_message_text_content(msg.render())

    def test_render_includes_timestamp(self) -> None:
        msg = UserMessage(content=to_text_content_blocks("hi"), created_at=_TS)
        assert "2024-06-01" in get_message_text_content(msg.render())

    def test_render_preserves_original_text_in_content(self) -> None:
        msg = UserMessage(content=to_text_content_blocks("hello world"), created_at=_TS)
        assert "hello world" in get_message_text_content(msg.render())

    def test_render_does_not_mutate_original(self) -> None:
        msg = UserMessage(content=to_text_content_blocks("hi"))
        msg.render()
        assert msg.content == to_text_content_blocks("hi")


class TestCompactionMessage:
    def test_is_subtype_of_human_message(self) -> None:
        assert isinstance(
            CompactionMessage(content=to_text_content_blocks("compact")), HumanMessage
        )

    def test_is_not_user_message(self) -> None:
        assert not is_user_message(CompactionMessage(content=to_text_content_blocks("compact")))

    def test_render_returns_compaction_message(self) -> None:
        msg = CompactionMessage(content=to_text_content_blocks("compact"), created_at=_TS)
        assert isinstance(msg.render(), CompactionMessage)

    def test_render_includes_harness_origin_tag(self) -> None:
        msg = CompactionMessage(content=to_text_content_blocks("compact"), created_at=_TS)
        assert "<origin>harness</origin>" in get_message_text_content(msg.render())

    def test_render_does_not_mutate_original(self) -> None:
        msg = CompactionMessage(content=to_text_content_blocks("compact"))
        msg.render()
        assert msg.content == to_text_content_blocks("compact")


class TestAgentToAgentMessage:
    def test_is_subtype_of_human_message(self) -> None:
        assert isinstance(
            AgentToAgentMessage(content=to_text_content_blocks("task"), origin=MessageOrigin.AGENT),
            HumanMessage,
        )

    def test_is_not_user_message(self) -> None:
        assert not is_user_message(
            AgentToAgentMessage(content=to_text_content_blocks("task"), origin=MessageOrigin.AGENT)
        )

    def test_render_returns_agent_to_agent_message(self) -> None:
        msg = AgentToAgentMessage(
            content=to_text_content_blocks("task"), origin=MessageOrigin.AGENT, created_at=_TS
        )
        assert isinstance(msg.render(), AgentToAgentMessage)

    def test_render_includes_origin_tag(self) -> None:
        msg = AgentToAgentMessage(
            content=to_text_content_blocks("task"), origin=MessageOrigin.AGENT, created_at=_TS
        )
        assert "<origin>agent</origin>" in get_message_text_content(msg.render())

    def test_render_reflects_provided_origin(self) -> None:
        msg = AgentToAgentMessage(
            content=to_text_content_blocks("task"), origin=MessageOrigin.HARNESS, created_at=_TS
        )
        assert "<origin>harness</origin>" in get_message_text_content(msg.render())

    def test_origin_defaults_to_agent(self) -> None:
        msg = AgentToAgentMessage(content=to_text_content_blocks("task"))
        assert msg.origin is MessageOrigin.AGENT

    def test_render_does_not_mutate_original(self) -> None:
        msg = AgentToAgentMessage(
            content=to_text_content_blocks("task"), origin=MessageOrigin.AGENT
        )
        msg.render()
        assert msg.content == to_text_content_blocks("task")


class TestToolOutputMessage:
    def test_is_a_human_message_from_a_tool(self) -> None:
        msg = ToolOutputMessage(content=to_text_content_blocks("screenshot"))
        assert isinstance(msg, HumanMessage)
        assert msg.origin is MessageOrigin.TOOL
        assert not is_user_message(msg)

    def test_render_tags_its_origin_and_keeps_images(self) -> None:
        image = {"type": "image", "base64": "iVBORw0KGgo=", "mime_type": "image/png"}
        msg = ToolOutputMessage(
            content=[{"type": "text", "text": "screenshot"}, image], created_at=_TS
        )
        rendered = msg.render()
        assert isinstance(rendered, ToolOutputMessage)
        assert "<origin>tool</origin>" in get_message_text_content(rendered)
        assert rendered.content[-1] == image
        assert msg.content[0] == {"type": "text", "text": "screenshot"}


class TestSkillMessage:
    def test_carries_a_skill_as_a_human_message_from_the_harness(self) -> None:
        msg = SkillMessage.of(Skill(name="alpha", content="alpha body"))
        assert isinstance(msg, HumanMessage)
        assert msg.origin is MessageOrigin.HARNESS
        assert (msg.skill, msg.path) == ("alpha", None)
        assert not is_user_message(msg)
        assert get_message_text_content(msg) == '<skill name="alpha">\nalpha body\n</skill>'

    def test_carries_a_skill_file(self) -> None:
        msg = SkillMessage.of(SkillFile(skill="alpha", path="references/deep.md", content="deep"))
        assert (msg.skill, msg.path) == ("alpha", "references/deep.md")
        assert get_message_text_content(msg) == (
            '<skill_file skill="alpha" path="references/deep.md">\ndeep\n</skill_file>'
        )

    def test_render_tags_its_origin_and_timestamp(self) -> None:
        msg = SkillMessage.of(Skill(name="alpha", content="alpha body")).model_copy(
            update={"created_at": _TS}
        )
        text = get_message_text_content(msg.render())
        assert "<origin>harness</origin>" in text
        assert _TS.isoformat()[:10] in text
        assert "alpha body" in text


_TS_START = datetime(2024, 5, 31, tzinfo=timezone.utc)
_TS_END = datetime(2024, 6, 1, tzinfo=timezone.utc)


def _summary_msg(content: str = "summary") -> SummaryMessage:
    return SummaryMessage(
        content=to_text_content_blocks(content),
        created_at=_TS_END,
        turn_start_timestamp=_TS_START,
        turn_end_timestamp=_TS_END,
    )


class TestSummaryMessage:
    def test_is_subtype_of_human_message(self) -> None:
        assert isinstance(_summary_msg(), HumanMessage)

    def test_render_returns_summary_message(self) -> None:
        assert isinstance(_summary_msg().render(), SummaryMessage)

    def test_render_includes_harness_origin_tag(self) -> None:
        assert "<origin>harness</origin>" in get_message_text_content(_summary_msg().render())

    def test_render_includes_summary_metadata_block(self) -> None:
        assert "<summary_metadata>" in get_message_text_content(_summary_msg().render())

    def test_render_includes_turn_start_timestamp(self) -> None:
        assert "2024-05-31" in get_message_text_content(_summary_msg().render())

    def test_render_includes_turn_end_timestamp(self) -> None:
        assert "2024-06-01" in get_message_text_content(_summary_msg().render())

    def test_render_preserves_content(self) -> None:
        assert "my summary text" in get_message_text_content(
            _summary_msg("my summary text").render()
        )

    def test_render_does_not_mutate_original(self) -> None:
        msg = _summary_msg("original")
        msg.render()
        assert msg.content == to_text_content_blocks("original")


class TestPlanMessage:
    def test_is_subtype_of_human_message(self) -> None:
        assert isinstance(PlanMessage(content=to_text_content_blocks("plan")), HumanMessage)

    def test_render_returns_plan_message(self) -> None:
        msg = PlanMessage(content=to_text_content_blocks("plan"), created_at=_TS)
        assert isinstance(msg.render(), PlanMessage)

    def test_render_includes_harness_origin_tag(self) -> None:
        msg = PlanMessage(content=to_text_content_blocks("p"), created_at=_TS)
        assert "<origin>harness</origin>" in get_message_text_content(msg.render())


class TestAgentMessage:
    def test_is_subtype_of_ai_message(self) -> None:
        assert isinstance(AgentMessage(content="response"), AIMessage)

    def test_from_langchain_preserves_content(self) -> None:
        raw = AIMessage(content="hello")
        msg = AgentMessage.from_langchain(raw)
        assert isinstance(msg, AgentMessage)
        assert msg.content == "hello"

    def test_from_langchain_preserves_tool_calls(self) -> None:
        raw = AIMessage(
            content="",
            tool_calls=[{"name": "t", "args": {"x": 1}, "id": "abc"}],
        )
        msg = AgentMessage.from_langchain(raw)
        assert len(msg.tool_calls) == 1
        assert msg.tool_calls[0]["name"] == "t"
        assert msg.tool_calls[0]["args"] == {"x": 1}

    def test_created_at_defaults_to_now(self) -> None:
        msg = AgentMessage(content="resp")
        assert msg.created_at is not None

    def test_origin_defaults_to_agent(self) -> None:
        msg = AgentMessage(content="resp")
        assert msg.origin == MessageOrigin.AGENT


class TestIsUserMessage:
    def test_user_message_returns_true(self) -> None:
        assert is_user_message(UserMessage(content=to_text_content_blocks("hi")))

    def test_compaction_message_returns_false(self) -> None:
        assert not is_user_message(CompactionMessage(content=to_text_content_blocks("compact")))

    def test_ai_message_returns_false(self) -> None:
        assert not is_user_message(AIMessage(content="resp"))

    def test_plain_human_message_returns_false(self) -> None:
        assert not is_user_message(HumanMessage(content="hi"))
