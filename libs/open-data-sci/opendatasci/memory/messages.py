"""Typed LangChain message subtypes — the only message classes used in this codebase."""

from datetime import datetime
from enum import StrEnum, auto
from typing import Any, final

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from pydantic import Field, field_validator

from opendatasci._utils.datetime_utils import datetime_now, to_local_timezone
from opendatasci._utils.message_utils import get_final_ai_message, get_message_text_content
from opendatasci._utils.mixins import RenderableMessageMixin
from opendatasci.entities.skills import Skill, SkillFile

__all__ = [
    "AgentMessage",
    "AgentToAgentMessage",
    "CompactionMessage",
    "PlanMessage",
    "SkillMessage",
    "SummaryMessage",
    "TaskMessage",
    "ToolOutputMessage",
    "UserMessage",
]

# ---------------------------------------------------------------------------
# HumanMessage subtypes
# ---------------------------------------------------------------------------


class MessageOrigin(StrEnum):
    """The origin of a message"""

    USER = auto()
    HARNESS = auto()
    AGENT = auto()
    TASK = auto()
    TOOL = auto()


def _with_metadata_tag(content: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
    """Prepend *tag* as a text block to *content*."""
    return [{"type": "text", "text": tag}, *content]


@final
class UserMessage(HumanMessage, RenderableMessageMixin["UserMessage"]):
    """A message that originated directly from the user."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.USER
    created_at: datetime = Field(default_factory=datetime_now)
    is_input_on_interrupt: bool = False

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _get_content(self) -> list[dict[str, Any]]:
        tag = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        return _with_metadata_tag(self.content, tag)

    def render(self) -> "UserMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class CompactionMessage(HumanMessage, RenderableMessageMixin["CompactionMessage"]):
    """A harness message carrying a compacted history recall block."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.HARNESS
    created_at: datetime = Field(default_factory=datetime_now)

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _get_content(self) -> list[dict[str, Any]]:
        tag = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        return _with_metadata_tag(self.content, tag)

    def render(self) -> "CompactionMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class AgentToAgentMessage(HumanMessage, RenderableMessageMixin["AgentToAgentMessage"]):
    """A message sent from one agent to another."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.AGENT
    created_at: datetime = Field(default_factory=datetime_now)

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _get_content(self) -> list[dict[str, Any]]:
        tag = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        return _with_metadata_tag(self.content, tag)

    def render(self) -> "AgentToAgentMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class TaskMessage(HumanMessage, RenderableMessageMixin["TaskMessage"]):
    """A worker's output delivered back to the main agent (e.g. a finished background task)."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.TASK
    created_at: datetime = Field(default_factory=datetime_now)

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _get_content(self) -> list[dict[str, Any]]:
        tag = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        return _with_metadata_tag(self.content, tag)

    def render(self) -> "TaskMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class ToolOutputMessage(HumanMessage, RenderableMessageMixin["ToolOutputMessage"]):
    """What a tool gives the model after its step, as a user message: what
    providers don't take in a tool result, such as a screenshot."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.TOOL
    created_at: datetime = Field(default_factory=datetime_now)

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _get_content(self) -> list[dict[str, Any]]:
        tag = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        return _with_metadata_tag(self.content, tag)

    def render(self) -> "ToolOutputMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class SkillMessage(HumanMessage, RenderableMessageMixin["SkillMessage"]):
    """A skill, or a file of one, the agent loaded: given to the model after the
    step that loaded it, as the next message in the conversation.

    It is not part of the system prompt: the conversation only grows, so a skill
    loaded mid-turn leaves the prompt before it, and the provider's cache of it,
    unchanged.
    """

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.HARNESS
    created_at: datetime = Field(default_factory=datetime_now)
    skill: str
    path: str | None = None

    @classmethod
    def of(cls, loaded: "Skill | SkillFile") -> "SkillMessage":
        """The message giving the model *loaded*."""
        if isinstance(loaded, Skill):
            text = f'<skill name="{loaded.name}">\n{loaded.content}\n</skill>'
            return cls(content=[{"type": "text", "text": text}], skill=loaded.name)
        text = (
            f'<skill_file skill="{loaded.skill}" path="{loaded.path}">\n'
            f"{loaded.content}\n</skill_file>"
        )
        return cls(content=[{"type": "text", "text": text}], skill=loaded.skill, path=loaded.path)

    def _get_content(self) -> list[dict[str, Any]]:
        tag = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        return _with_metadata_tag(self.content, tag)

    def render(self) -> "SkillMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class SummaryMessage(HumanMessage, RenderableMessageMixin["SummaryMessage"]):
    """Harness-constructed message carrying a turn-summary recall."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.HARNESS
    created_at: datetime = Field(default_factory=datetime_now)
    turn_start_timestamp: datetime
    turn_end_timestamp: datetime

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _get_content(self) -> list[dict[str, Any]]:
        message_meta = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        summary_meta = (
            f"<summary_metadata>\n"
            f"  <turn_start_timestamp>{to_local_timezone(self.turn_start_timestamp).isoformat()}</turn_start_timestamp>\n"
            f"  <turn_end_timestamp>{to_local_timezone(self.turn_end_timestamp).isoformat()}</turn_end_timestamp>\n"
            f"</summary_metadata>"
        )
        return [
            {"type": "text", "text": message_meta},
            {"type": "text", "text": summary_meta},
            *self.content,
        ]

    def render(self) -> "SummaryMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class PlanMessage(HumanMessage, RenderableMessageMixin["PlanMessage"]):
    """Harness-constructed message carrying the current session plan."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin = MessageOrigin.HARNESS
    created_at: datetime = Field(default_factory=datetime_now)

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _get_content(self) -> list[dict[str, Any]]:
        tag = (
            f"<message_metadata>"
            f"<origin>{self.origin}</origin>"
            f"<timestamp>{to_local_timezone(self.created_at).isoformat()}</timestamp>"
            f"</message_metadata>"
        )
        return _with_metadata_tag(self.content, tag)

    def render(self) -> "PlanMessage":
        return self.model_copy(update={"content": self._get_content()}, deep=True)


@final
class AgentMessage(AIMessage):
    """A message produced by the LLM agent."""

    origin: MessageOrigin = MessageOrigin.AGENT
    created_at: datetime = Field(default_factory=datetime_now)

    @classmethod
    def from_langchain(cls, msg: AIMessage) -> "AgentMessage":
        return cls.model_validate(msg.model_dump())


def is_user_message(msg: BaseMessage) -> bool:
    """Return ``True`` if *msg* is a message that originated from the user."""
    return isinstance(msg, UserMessage)


def is_ongoing_turn(turn: list[BaseMessage]) -> bool:
    """Return ``True`` if *turn* is an active, in-progress ReAct turn.

    A valid ongoing turn starts with any ``HumanMessage`` and ends with either
    an ``AIMessage`` carrying pending tool calls, a ``ToolMessage``, or a
    ``UserMessage`` flagged as an interrupt reply.
    """
    if not turn or not isinstance(turn[0], HumanMessage):
        return False
    last = turn[-1]
    if isinstance(last, ToolMessage):
        return True
    if isinstance(last, UserMessage):
        return last.is_input_on_interrupt
    return isinstance(last, AIMessage) and bool(last.tool_calls)


TurnStartMessage = UserMessage | TaskMessage | AgentToAgentMessage
"""What can start a turn: the user, a finished background task or another agent."""


def get_turn_start_timestamp(turn_messages: list[BaseMessage]) -> datetime:
    first = turn_messages[0]
    if not isinstance(first, TurnStartMessage):
        raise ValueError(f"A {type(first).__name__} can't start a turn")
    return first.created_at


def get_turn_end_timestamp(turn_messages: list[BaseMessage]) -> datetime | None:
    final_ai = get_final_ai_message(turn_messages)
    return final_ai.created_at if isinstance(final_ai, AgentMessage) else None


def render_turn(messages: list[BaseMessage]) -> str:
    """Render a sequence of messages (a full turn or an ongoing slice) as a readable string.

    Each message type is formatted as follows:

    - ``HumanMessage`` → ``User: <content>``
    - A loaded skill → ``[SKILL LOADED: <skill>]`` or ``[SKILL FILE LOADED: <skill>/<path>]``,
      without its content
    - ``AIMessage`` with tool calls → ``[TOOL CALL: <name>]\\n<args>`` (one entry per call)
    - ``AIMessage`` without tool calls → ``Agent: <text>``
    - ``ToolMessage`` → ``[TOOL OUTPUT]\\n<content>``

    Other message types are silently skipped.
    """
    parts: list[str] = []
    for msg in messages:
        if isinstance(msg, SkillMessage):
            if msg.path is None:
                parts.append(f"[SKILL LOADED: {msg.skill}]")
            else:
                parts.append(f"[SKILL FILE LOADED: {msg.skill}/{msg.path}]")
        elif isinstance(msg, HumanMessage):
            content = get_message_text_content(msg)
            if content:
                parts.append(f"User: {content}")
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                args_str = str(tc.get("args", {}))
                parts.append(f"[TOOL CALL: {tc['name']}]\n{args_str}")
        elif isinstance(msg, AIMessage):
            text = get_message_text_content(msg).strip()
            if text:
                parts.append(f"Agent: {text}")
        elif isinstance(msg, ToolMessage):
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            parts.append(f"[TOOL OUTPUT]\n{content}")
    return "\n\n".join(parts) if parts else "(no messages)"
