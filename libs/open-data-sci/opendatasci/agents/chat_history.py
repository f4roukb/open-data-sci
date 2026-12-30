"""Agent-level chat memory: rolling turn summaries and per-call context assembly."""

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci._utils.mixins import RenderableMessageMixin
from opendatasci._utils.text_utils import clip_output
from opendatasci.memory.chat_memory import (
    ChatHistoryCompaction,
    ChatTurnContext,
    ChatTurnSummarizer,
    ChatTurnSummary,
)
from opendatasci.memory.messages import (
    CompactionMessage,
    PlanMessage,
    SummaryMessage,
    is_ongoing_turn,
)
from opendatasci.memory.plans import Plan
from opendatasci.memory.turn_memory import AgentLoopCompactor

logger = logging.getLogger(__name__)

CHAT_MAX_TURN_SUMMARIES: int = 25
_CHAT_TURN_SUMMARY_WINDOW_SIZE: int = 10
# Past the window, the oldest summaries are dropped this many at a time, so the
# start of the summaries, and the prompt prefix providers cache, changes every
# few turns rather than every turn.
_CHAT_TURN_SUMMARY_DROP_BATCH: int = 5
# How many times a context can be shrunk: by then, tool results are cut down to
# their first and last few hundred characters, and cutting further gains nothing.
MAX_SHRINK: int = 7
# What tool results are cut to the first time, then halved.
_SHRUNK_RESULT_CHARS: int = 15_000


def _with_shorter_result(message: BaseMessage, max_chars: int) -> BaseMessage:
    """*message*, cut to *max_chars* if it is a tool's result."""
    if not isinstance(message, ToolMessage) or not isinstance(message.content, str):
        return message
    return message.model_copy(update={"content": clip_output(message.content, max_chars)})


class BaseChatHistoryBuilder(ABC):
    @abstractmethod
    def schedule_turn_summarization(self, turn_messages: list[BaseMessage]) -> None:
        """Schedule background summarization of a completed turn."""

    @abstractmethod
    def cancel_pending_tasks(self) -> None:
        """Discard any pending without recording it."""

    @property
    @abstractmethod
    def has_pending_tasks(self) -> bool:
        """Whether a turn's summary is pending, not yet recorded."""

    @abstractmethod
    async def flush_pending_tasks(self) -> ChatTurnSummary | None:
        """Await and clear the pending tasks, returning its result or ``None``."""

    @abstractmethod
    async def build(
        self,
        messages: list[BaseMessage],
        turn_summaries: list[ChatTurnSummary],
        chat_history_compaction: ChatHistoryCompaction | None,
        plan: Plan | None = None,
        shrink: int = 0,
    ) -> ChatTurnContext:
        """Build the :class:`ChatTurnContext` for the current LLM call.

        *shrink* is how many times the model rejected this call's context as too
        long. The first time, the turn's earlier steps are compacted; then the
        tool results left are cut to half the length each time.
        """


class ChatHistoryBuilder(BaseChatHistoryBuilder):
    """Builds the per-call :class:`ChatTurnContext` from agent state.

    Assembles the message list for each LLM call: rolls in pending turn summaries,
    optionally compacts an oversized ongoing turn, prepends summary and plan recall
    messages, then renders everything for the LLM.

    Pass a *loop_compactor_llm* and an *autocompaction_threshold* to enable
    mid-turn compaction; omit either to disable it.
    """

    def __init__(
        self,
        summarizer_llm: BaseChatModel | None,
        loop_compactor_llm: Any | None = None,
        autocompaction_threshold: int | None = None,
        window_size: int = _CHAT_TURN_SUMMARY_WINDOW_SIZE,
    ) -> None:
        if window_size > CHAT_MAX_TURN_SUMMARIES:
            raise ValueError(
                f"window_size ({window_size}) exceeds CHAT_MAX_TURN_SUMMARIES ({CHAT_MAX_TURN_SUMMARIES})"
            )

        self._summarizer = ChatTurnSummarizer(summarizer_llm=summarizer_llm)
        self._loop_compactor = (
            AgentLoopCompactor(llm=loop_compactor_llm) if loop_compactor_llm is not None else None
        )
        self._autocompaction_threshold = autocompaction_threshold
        self._window_size = window_size
        self._pending_task: asyncio.Task[ChatTurnSummary | None] | None = None

    def schedule_turn_summarization(self, turn_messages: list[BaseMessage]) -> None:
        """Schedule background summarization of *completed_turn_messages*.

        Raises:
            ValueError: if the turn is still in progress (incomplete).
            ValueError: if the turn is empty.
        """
        if not turn_messages:
            raise ValueError("Cannot summarize an empty turn")
        if is_ongoing_turn(turn_messages):
            raise ValueError("Cannot summarize an ongoing (incomplete) turn")
        self._pending_task = asyncio.create_task(self._summarizer.summarize_turn(turn_messages))

    def _build_plan_message(self, plan: Plan) -> PlanMessage:
        """Build a recall message for *plan*, preserving its original timestamp."""
        return PlanMessage(
            content=to_text_content_blocks(plan.to_content()), created_at=plan.created_at
        )

    def _build_compaction_message(self, compaction: "ChatHistoryCompaction") -> CompactionMessage:
        """Convert *compaction* into a stamped recall message."""
        return CompactionMessage(
            content=to_text_content_blocks(compaction.to_content()),
            created_at=compaction.compacted_at,
        )

    def _build_summary_messages(
        self, turn_summaries: list[ChatTurnSummary]
    ) -> list[SummaryMessage]:
        """Convert *turn_summaries* into stamped recall messages, oldest first.

        Returns an empty list when *turn_summaries* is empty.
        """
        return [
            SummaryMessage(
                content=to_text_content_blocks(summary.to_content()),
                created_at=summary.turn_end_timestamp,
                turn_start_timestamp=summary.turn_start_timestamp,
                turn_end_timestamp=summary.turn_end_timestamp,
            )
            for summary in turn_summaries
        ]

    @property
    def has_pending_tasks(self) -> bool:
        """Whether a turn's summary is pending, not yet recorded."""
        return self._pending_task is not None

    def cancel_pending_tasks(self) -> None:
        """Discard any pending task without recording it."""
        if self._pending_task is not None:
            self._pending_task.cancel()
            self._pending_task = None

    async def flush_pending_tasks(self) -> ChatTurnSummary | None:
        """Await and clear the pending tasks, returning its result or ``None``."""
        if self._pending_task is None:
            return None
        task, self._pending_task = self._pending_task, None
        try:
            return await task
        except asyncio.CancelledError:
            return None
        except Exception:
            logger.exception("Background summarization task failed")
            return None

    async def build(
        self,
        messages: list[BaseMessage],
        turn_summaries: list[ChatTurnSummary],
        chat_history_compaction: "ChatHistoryCompaction | None",
        plan: Plan | None = None,
        shrink: int = 0,
    ) -> ChatTurnContext:
        """Build the :class:`ChatTurnContext` for the current LLM call.

        *shrink* is how many times the model rejected this call's context as too
        long. The first time, the turn's earlier steps are compacted; then the
        tool results left are cut to half the length each time.
        """
        summaries = list(turn_summaries)

        record = await self.flush_pending_tasks()
        if record is not None:
            summaries.append(record)
        batch = min(_CHAT_TURN_SUMMARY_DROP_BATCH, self._window_size)
        while len(summaries) > self._window_size:
            summaries = summaries[batch:]

        # Once the summary window is full the compaction is no longer needed —
        # recent summaries cover enough history on their own.
        if len(summaries) >= self._window_size:
            chat_history_compaction = None

        messages = list(messages)
        if self._loop_compactor is not None and is_ongoing_turn(messages):
            turn, messages = messages, self._loop_compactor.apply(messages)
            if shrink or (
                self._autocompaction_threshold is not None
                and self._loop_compactor.estimate_tokens(messages) > self._autocompaction_threshold
            ):
                messages = await self._loop_compactor.compact(turn)
        if shrink > 1:
            messages = [
                _with_shorter_result(m, _SHRUNK_RESULT_CHARS >> (shrink - 2)) for m in messages
            ]

        recap_messages: list[CompactionMessage | SummaryMessage] = []
        if chat_history_compaction is not None:
            recap_messages.append(self._build_compaction_message(chat_history_compaction))
        recap_messages.extend(self._build_summary_messages(summaries))

        plan_messages = [self._build_plan_message(plan)] if plan is not None else []

        combined = recap_messages + plan_messages + messages
        return ChatTurnContext(
            messages=[m.render() if isinstance(m, RenderableMessageMixin) else m for m in combined],
            turn_summaries=summaries,
            chat_history_compaction=chat_history_compaction,
        )
