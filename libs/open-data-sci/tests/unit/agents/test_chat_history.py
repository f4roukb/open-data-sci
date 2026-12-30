"""Unit tests for opendatasci.agents.chat_history.

Covers ChatHistoryBuilder context assembly and its recall-message builders.
"""

import asyncio
from datetime import datetime, timezone

import pytest
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from opendatasci._utils.message_utils import get_message_text_content, to_text_content_blocks
from opendatasci.agents.chat_history import ChatHistoryBuilder
from opendatasci.memory.chat_memory import (
    ChatHistoryCompaction,
    ChatTurnContext,
    ChatTurnSummary,
    TurnStepBatchSummary,
)
from opendatasci.memory.messages import (
    AgentMessage,
    PlanMessage,
    SummaryMessage,
    UserMessage,
)
from opendatasci.memory.plans import Plan

_TS1 = datetime(2024, 6, 1, tzinfo=timezone.utc)
_TS2 = datetime(2024, 6, 2, tzinfo=timezone.utc)


def _completed_turn(query: str = "my query", answer: str = "my answer") -> list[BaseMessage]:
    return [
        UserMessage(content=to_text_content_blocks(query), created_at=_TS1),
        AgentMessage(content=answer),
    ]


def _step_batch(
    goal: str = "did something",
    actions: str = "tried a tool",
    outcome: str = "it worked",
    key_observations: str = "nothing notable",
    artifacts: list[str] | None = None,
) -> TurnStepBatchSummary:
    return TurnStepBatchSummary(
        goal=goal,
        actions=actions,
        outcome=outcome,
        key_observations=key_observations,
        artifacts=artifacts or [],
    )


def _summary(
    user: str = "q",
    agent: str = "a",
    step_batches: list[TurnStepBatchSummary] | None = None,
    ts_start: datetime = _TS1,
    ts_end: datetime = _TS2,
) -> ChatTurnSummary:
    return ChatTurnSummary(
        turn_start_timestamp=ts_start,
        turn_end_timestamp=ts_end,
        user_message=user,
        step_batches=step_batches if step_batches is not None else [_step_batch()],
        agent_response=agent,
    )


# ---------------------------------------------------------------------------
# ChatHistoryBuilder
# ---------------------------------------------------------------------------


class TestChatHistoryBuilder:
    def _builder(self, window_size: int = 3, **kwargs) -> ChatHistoryBuilder:
        return ChatHistoryBuilder(summarizer_llm=None, window_size=window_size, **kwargs)

    async def test_build_no_summaries_renders_ongoing_turn_only(self) -> None:
        builder = self._builder()
        ctx = await builder.build([UserMessage(content=to_text_content_blocks("hi"))], [], None)
        assert isinstance(ctx, ChatTurnContext)
        assert ctx.turn_summaries == []
        assert len(ctx.messages) == 1
        assert "hi" in get_message_text_content(ctx.messages[0])

    async def test_build_flushes_and_prepends_recap_messages(self) -> None:
        builder = self._builder()
        builder.schedule_turn_summarization(_completed_turn("first query", "first answer"))
        ctx = await builder.build([UserMessage(content=to_text_content_blocks("second"))], [], None)
        assert len(ctx.turn_summaries) == 1
        assert len(ctx.messages) == 2
        assert "first query" in get_message_text_content(ctx.messages[0])
        assert "second" in get_message_text_content(ctx.messages[1])

    async def test_messages_are_rendered_with_metadata_tag(self) -> None:
        builder = self._builder()
        ctx = await builder.build([UserMessage(content=to_text_content_blocks("hi"))], [], None)
        assert "<message_metadata>" in get_message_text_content(ctx.messages[0])

    async def test_all_messages_are_human_messages(self) -> None:
        builder = self._builder()
        builder.schedule_turn_summarization(_completed_turn("q", "a"))
        ctx = await builder.build([UserMessage(content=to_text_content_blocks("next"))], [], None)
        assert not any(isinstance(m, SystemMessage) for m in ctx.messages)
        assert all(isinstance(m, HumanMessage) for m in ctx.messages)

    async def test_flush_pending_tasks_no_task_is_none(self) -> None:
        builder = self._builder()
        assert await builder.flush_pending_tasks() is None

    async def test_cancel_pending_tasks_discards_summary(self) -> None:
        builder = self._builder()
        builder.schedule_turn_summarization(_completed_turn())
        builder.cancel_pending_tasks()
        ctx = await builder.build([UserMessage(content=to_text_content_blocks("x"))], [], None)
        assert ctx.turn_summaries == []
        assert len(ctx.messages) == 1

    async def test_flush_pending_tasks_swallows_failure(self) -> None:
        builder = self._builder()

        async def boom() -> ChatTurnSummary:
            raise RuntimeError("boom")

        builder._pending_task = asyncio.create_task(boom())
        assert await builder.flush_pending_tasks() is None

    async def test_schedule_ongoing_turn_raises(self) -> None:
        builder = self._builder()
        ongoing = [
            UserMessage(content=to_text_content_blocks("q")),
            AgentMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}]),
        ]
        with pytest.raises(ValueError, match="ongoing"):
            builder.schedule_turn_summarization(ongoing)
        assert builder._pending_task is None

    async def test_schedule_empty_history_raises(self) -> None:
        builder = self._builder()
        with pytest.raises(ValueError, match="empty"):
            builder.schedule_turn_summarization([])

    async def test_plan_message_appended_after_recap_before_ongoing_turn(self) -> None:
        builder = self._builder()
        builder.schedule_turn_summarization(_completed_turn())
        ctx = await builder.build(
            [UserMessage(content=to_text_content_blocks("x"))],
            [],
            None,
            plan=Plan(content="do the thing"),
        )
        assert len(ctx.messages) == 3
        assert "current_plan" in get_message_text_content(ctx.messages[1])
        assert "x" in get_message_text_content(ctx.messages[2])

    async def test_no_plan_message_without_a_plan(self) -> None:
        builder = self._builder()
        ctx = await builder.build([UserMessage(content=to_text_content_blocks("x"))], [], None)
        assert len(ctx.messages) == 1

    async def test_compaction_message_included_when_below_window(self) -> None:
        builder = self._builder(window_size=5)
        compaction = ChatHistoryCompaction(
            compacted_at=_TS1, timespan=(_TS1, _TS2), content="folded"
        )
        ctx = await builder.build(
            [UserMessage(content=to_text_content_blocks("x"))], [], compaction
        )
        assert len(ctx.messages) == 2
        assert "folded" in get_message_text_content(ctx.messages[0])

    async def test_compaction_cleared_when_window_full(self) -> None:
        builder = self._builder(window_size=2)
        summaries = [_summary(), _summary()]
        compaction = ChatHistoryCompaction(compacted_at=_TS1, timespan=None, content="folded")
        ctx = await builder.build(
            [UserMessage(content=to_text_content_blocks("x"))], summaries, compaction
        )
        assert ctx.chat_history_compaction is None

    async def _kept(self, builder: ChatHistoryBuilder, count: int) -> list[str]:
        summaries = [_summary(user=f"q{i}") for i in range(count)]
        ctx = await builder.build(
            [UserMessage(content=to_text_content_blocks("x"))], summaries, None
        )
        return [s.user_message for s in ctx.turn_summaries]

    async def test_summaries_are_kept_up_to_the_window(self) -> None:
        builder = ChatHistoryBuilder(summarizer_llm=None)
        assert await self._kept(builder, 10) == [f"q{i}" for i in range(10)]

    async def test_past_the_window_the_oldest_five_are_dropped_at_once(self) -> None:
        """Dropping one summary a turn would change the start of the summaries every
        turn, and with it the prompt prefix the provider caches. Dropping five at a
        time changes it every fifth turn."""
        builder = ChatHistoryBuilder(summarizer_llm=None)
        assert await self._kept(builder, 11) == [f"q{i}" for i in range(5, 11)]

    async def test_the_dropped_summaries_leave_the_prompt(self) -> None:
        builder = ChatHistoryBuilder(summarizer_llm=None)
        summaries = [_summary(user=f"q{i}") for i in range(11)]
        ctx = await builder.build(
            [UserMessage(content=to_text_content_blocks("x"))], summaries, None
        )
        rendered = " ".join(get_message_text_content(m) for m in ctx.messages)
        assert "q5" in rendered
        assert "q4" not in rendered

    async def test_a_window_smaller_than_five_drops_down_to_fit(self) -> None:
        assert len(await self._kept(self._builder(window_size=2), 5)) <= 2


# ---------------------------------------------------------------------------
# ChatHistoryBuilder._build_plan_message
# ---------------------------------------------------------------------------


class TestBuildPlanMessage:
    _builder = ChatHistoryBuilder(summarizer_llm=None)

    def test_wraps_content_in_current_plan_tags(self) -> None:
        plan = Plan(content="Step 1: do X")
        message = self._builder._build_plan_message(plan)
        assert isinstance(message, PlanMessage)
        assert "<current_plan>" in get_message_text_content(message)
        assert "Step 1: do X" in get_message_text_content(message)

    def test_returns_plan_message_type(self) -> None:
        message = self._builder._build_plan_message(Plan(content="x"))
        assert isinstance(message, PlanMessage)

    def test_keeps_the_plans_timestamp(self) -> None:
        ts = datetime(2024, 6, 1, tzinfo=timezone.utc)
        message = self._builder._build_plan_message(Plan(content="x", created_at=ts))
        assert message.created_at == ts


# ---------------------------------------------------------------------------
# ChatHistoryBuilder._build_summary_messages
# ---------------------------------------------------------------------------


class TestBuildSummaryMessages:
    _builder = ChatHistoryBuilder(summarizer_llm=None)

    def test_empty_renders_nothing(self) -> None:
        assert self._builder._build_summary_messages([]) == []

    def test_one_message_per_summary(self) -> None:
        result = self._builder._build_summary_messages([_summary()])
        assert len(result) == 1
        assert isinstance(result[0], SummaryMessage)

    def test_content_contains_summary_text(self) -> None:
        result = self._builder._build_summary_messages(
            [_summary(user="What is X?", agent="X is Y.")]
        )
        assert "What is X?" in get_message_text_content(result[0])
        assert "X is Y." in get_message_text_content(result[0])

    def test_returns_summary_message_type(self) -> None:
        result = self._builder._build_summary_messages([_summary()])
        assert isinstance(result[0], SummaryMessage)

    def test_summaries_kept_in_order(self) -> None:
        result = self._builder._build_summary_messages(
            [_summary(user="first"), _summary(user="second")]
        )
        assert "first" in get_message_text_content(result[0])
        assert "second" in get_message_text_content(result[1])
