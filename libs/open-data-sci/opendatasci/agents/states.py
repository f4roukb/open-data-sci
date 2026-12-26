from abc import ABC
from dataclasses import dataclass, field
from typing import Annotated, Any

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from langgraph.types import Interrupt

from opendatasci._utils.message_utils import is_final_ai_message
from opendatasci.agents.chat_history import CHAT_MAX_TURN_SUMMARIES as MAX_TURN_SUMMARIES
from opendatasci.entities.modes import AgentMode, OpenDataSciMode
from opendatasci.entities.skills import Skill, SkillFile
from opendatasci.memory.chat_memory import (
    ChatHistoryCompaction,
    ChatTurnSummary,
)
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
)
from opendatasci.memory.plans import Plan

STATE_TYPES: tuple[type, ...] = (
    AgentMessage,
    AgentToAgentMessage,
    CompactionMessage,
    PlanMessage,
    SkillMessage,
    SummaryMessage,
    TaskMessage,
    ToolOutputMessage,
    UserMessage,
    MessageOrigin,
    ChatTurnSummary,
    ChatHistoryCompaction,
    Skill,
    SkillFile,
    AgentMode,
    OpenDataSciMode,
    Plan,
)
"""The types of OpenDataSci a saved state contains. A checkpointer reads them back
with ``JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)`` as its serializer;
LangGraph warns about unregistered ones, and will refuse them."""


def _reduce_turn_summaries(
    current: list[ChatTurnSummary], incoming: list[ChatTurnSummary]
) -> list[ChatTurnSummary]:
    """Replace the summary list, capping silently at ``MAX_TURN_SUMMARIES``.

    The cap is a safeguard: in normal operation the node always writes a
    windowed slice that never exceeds ``MAX_TURN_SUMMARIES``.
    """
    return incoming[-MAX_TURN_SUMMARIES:]


def _reduce_to_ongoing_turn(
    current_turn_messages: list[BaseMessage], incoming_messages: list[BaseMessage]
) -> list[BaseMessage]:
    """Keep ``AgentState.messages`` scoped to the current turn only.

    Appends *incoming_messages* (tool calls, tool results, the next agent step,
    or a maintenance ``RemoveMessage`` from ``rewind_turn``/``clear_chat_history``)
    while the turn is still in progress — same behaviour as LangGraph's
    ``add_messages``. Only when a new user message arrives *after* the current
    turn has completed (its last message is a final AIMessage with no pending
    tool calls — the same check ``graphs.py`` uses to route to ``end``) does the
    turn reset from scratch instead of accumulating onto the old one: completed
    turns live on only as :class:`~opendatasci.memory.chat_memory.ChatTurnSummary`
    entries, never as raw messages.
    """
    starts_new_turn = any(isinstance(m, HumanMessage) for m in incoming_messages)
    if current_turn_messages and starts_new_turn and is_final_ai_message(current_turn_messages[-1]):
        return add_messages([], incoming_messages)  # type: ignore[arg-type, return-value]
    return add_messages(current_turn_messages, incoming_messages)  # type: ignore[arg-type, return-value]


def _keep_latest(current: AgentMode, incoming: AgentMode) -> AgentMode:
    """Allow several writes in one step (parallel ``switch_mode`` calls): the last one wins."""
    return incoming


@dataclass
class BaseAgentState(ABC):
    """Base class for all agent states."""

    interrupts: list[Interrupt] = field(default_factory=list)


@dataclass
class AgentState(BaseAgentState):
    """Shared state passed between nodes in the main agent graph.

    ``messages`` holds only the *ongoing* conversation turn (see
    :func:`_reduce_to_ongoing_turn`) — completed turns are folded into
    ``turn_summaries`` instead of accumulating here.
    """

    messages: Annotated[list[Any], _reduce_to_ongoing_turn] = field(default_factory=list)
    turn_summaries: Annotated[list[ChatTurnSummary], _reduce_turn_summaries] = field(
        default_factory=list
    )
    chat_history_compaction: ChatHistoryCompaction | None = None
    # Never more than one element each for now — the active skill and the
    # bundled file of it (e.g. ``references/x.md``) loaded alongside it.
    active_skills: list[Skill] = field(default_factory=list)
    active_skill_files: list[SkillFile] = field(default_factory=list)
    mode: Annotated[AgentMode, _keep_latest] = AgentMode.EXECUTION
    # Recorded by exit_plan_mode and recalled on every turn until /clear.
    plan: Plan | None = None


@dataclass
class WorkerAgentState(BaseAgentState):
    """Shared state passed between nodes in a worker agent graph."""

    messages: list[Any] = field(default_factory=list)
    active_skills: list[Skill] = field(default_factory=list)
    active_skill_files: list[SkillFile] = field(default_factory=list)
