"""Typed LangChain message subtypes — the only message classes used in this codebase."""

from datetime import datetime
from enum import StrEnum, auto
from typing import Any, Self, final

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
    """Where a message in the conversation came from.

    An :class:`~opendatasci.Invocation` is from the user, a task or an agent.

    Attributes:
        USER: The user typed it.
        HARNESS: OpenDataSci wrote it, e.g. a summary of earlier turns.
        AGENT: Another agent in the workspace sent it.
        TASK: It is a background task's result.
        TOOL: A tool left it for the model, e.g. an image.
    """

    USER = auto()
    HARNESS = auto()
    AGENT = auto()
    TASK = auto()
    TOOL = auto()


class _TaggedHumanMessage(HumanMessage):
    """What the human messages below share: content blocks, where the message
    came from and when, and :meth:`render`, which tags the content with both."""

    content: list[dict[str, Any]]  # type: ignore[assignment]
    origin: MessageOrigin
    created_at: datetime = Field(default_factory=datetime_now)

    @field_validator("content")
    @classmethod
    def _validate_content_blocks(cls, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not all(isinstance(block, dict) and "type" in block for block in blocks):
            raise ValueError(
                "content must be a list of content-block dicts, each with a 'type' key"
            )
        return blocks

    def _metadata(self) -> list[str]:
        """The tags put before the content, one text block each."""
        timestamp = to_local_timezone(self.created_at).isoformat()
        return [
            f"<message_metadata><origin>{self.origin}</origin>"
            f"<timestamp>{timestamp}</timestamp></message_metadata>"
        ]

    def render(self) -> Self:
        """An LLM-ready copy, its content tagged with :meth:`_metadata`."""
        tags = [{"type": "text", "text": tag} for tag in self._metadata()]
        return self.model_copy(update={"content": [*tags, *self.content]}, deep=True)


@final
class UserMessage(_TaggedHumanMessage, RenderableMessageMixin["UserMessage"]):
    """What the user wrote."""

    origin: MessageOrigin = MessageOrigin.USER


@final
class CompactionMessage(_TaggedHumanMessage, RenderableMessageMixin["CompactionMessage"]):
    """The summary made by :meth:`Agent.compact_chat_history`, for the model."""

    origin: MessageOrigin = MessageOrigin.HARNESS


@final
class AgentToAgentMessage(_TaggedHumanMessage, RenderableMessageMixin["AgentToAgentMessage"]):
    """A message sent from one agent to another."""

    origin: MessageOrigin = MessageOrigin.AGENT


@final
class TaskMessage(_TaggedHumanMessage, RenderableMessageMixin["TaskMessage"]):
    """The result of a background task, or an update on one."""

    origin: MessageOrigin = MessageOrigin.TASK


@final
class ToolOutputMessage(_TaggedHumanMessage, RenderableMessageMixin["ToolOutputMessage"]):
    """What a tool gives the model after its step, as a user message: what
    providers don't take in a tool result, such as a screenshot."""

    origin: MessageOrigin = MessageOrigin.TOOL


@final
class SkillMessage(_TaggedHumanMessage, RenderableMessageMixin["SkillMessage"]):
    """A skill, or a file of one, the agent loaded: given to the model after the
    step that loaded it, as the next message in the conversation.

    It is not part of the system prompt: the conversation only grows, so a skill
    loaded mid-turn leaves the prompt before it, and the provider's cache of it,
    unchanged.

    Attributes:
        skill: The skill's name.
        path: The file, or ``None`` for the skill itself.
    """

    origin: MessageOrigin = MessageOrigin.HARNESS
    skill: str
    path: str | None = None

    @classmethod
    def of(cls, loaded: "Skill | SkillFile") -> "SkillMessage":
        """The message giving the model a skill, or a file of one.

        Args:
            loaded: The skill or file.
        """
        if isinstance(loaded, Skill):
            text = f'<skill name="{loaded.name}">\n{loaded.content}\n</skill>'
            return cls(content=[{"type": "text", "text": text}], skill=loaded.name)
        text = (
            f'<skill_file skill="{loaded.skill}" path="{loaded.path}">\n'
            f"{loaded.content}\n</skill_file>"
        )
        return cls(content=[{"type": "text", "text": text}], skill=loaded.skill, path=loaded.path)


@final
class SummaryMessage(_TaggedHumanMessage, RenderableMessageMixin["SummaryMessage"]):
    """The summary of an earlier turn, for the model.

    Attributes:
        turn_start_timestamp: When the turn started.
        turn_end_timestamp: When it ended.
    """

    origin: MessageOrigin = MessageOrigin.HARNESS
    turn_start_timestamp: datetime
    turn_end_timestamp: datetime

    def _metadata(self) -> list[str]:
        start = to_local_timezone(self.turn_start_timestamp).isoformat()
        end = to_local_timezone(self.turn_end_timestamp).isoformat()
        return [
            *super()._metadata(),
            f"<summary_metadata>\n"
            f"  <turn_start_timestamp>{start}</turn_start_timestamp>\n"
            f"  <turn_end_timestamp>{end}</turn_end_timestamp>\n"
            f"</summary_metadata>",
        ]


@final
class PlanMessage(_TaggedHumanMessage, RenderableMessageMixin["PlanMessage"]):
    """The agent's plan, for the model."""

    origin: MessageOrigin = MessageOrigin.HARNESS


@final
class AgentMessage(AIMessage):
    """What the model wrote, and the tools it called."""

    origin: MessageOrigin = MessageOrigin.AGENT
    created_at: datetime = Field(default_factory=datetime_now)

    @classmethod
    def from_langchain(cls, msg: AIMessage) -> "AgentMessage":
        """The same message, with its origin and time.

        Args:
            msg: What the model returned.
        """
        return cls.model_validate(msg.model_dump())


def is_user_message(msg: BaseMessage) -> bool:
    """Return ``True`` if *msg* is a message that originated from the user."""
    return isinstance(msg, UserMessage)


def is_ongoing_turn(turn: list[BaseMessage]) -> bool:
    """Return ``True`` if *turn* is an active, in-progress ReAct turn.

    A valid ongoing turn starts with any ``HumanMessage`` and its last step is an
    ``AIMessage`` carrying tool calls or their ``ToolMessage``, whatever reached the
    agent since (e.g. a message the user sent while it worked).
    """
    if not turn or not isinstance(turn[0], HumanMessage):
        return False
    last_step = next((m for m in reversed(turn) if not isinstance(m, HumanMessage)), None)
    return isinstance(last_step, ToolMessage) or (
        isinstance(last_step, AIMessage) and bool(last_step.tool_calls)
    )


TurnStartMessage = UserMessage | TaskMessage | AgentToAgentMessage
"""What can start a turn: the user, a finished background task or another agent."""


def get_turn_start_timestamp(turn_messages: list[BaseMessage]) -> datetime:
    first = turn_messages[0]
    if not isinstance(first, TurnStartMessage):
        raise ValueError(f"A {type(first).__name__} can't start a turn")
    return first.created_at


def get_turn_request(turn_messages: list[BaseMessage]) -> str:
    """What was asked for in the turn: the messages that started it and, when the
    user stopped it to say something else, those too."""
    return "\n\n".join(
        get_message_text_content(message)
        for message in turn_messages
        if message is turn_messages[0] or is_user_message(message)
    )


def get_turn_updates(turn_messages: list[BaseMessage]) -> str:
    """What the agent told the user along the turn: the text of each of its
    messages or, without any, the ``communication`` of its tool calls."""
    updates: list[str] = []
    for message in turn_messages:
        if isinstance(message, AIMessage):
            told = (call["args"].get("communication") for call in message.tool_calls)
            text = get_message_text_content(message)
            updates.extend([text] if text else [t for t in told if t])
    return "\n\n".join(updates)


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
