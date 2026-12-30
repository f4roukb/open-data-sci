"""Unit tests for opendatasci.memory.chat_memory.

Covers ChatTurnSummary rendering, ChatTurnSummarizer fallback path,
and ChatHistoryCompactor.
"""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci._utils.mixins import LLMDigestibleMixin
from opendatasci.memory.chat_memory import (
    ChatHistoryCompaction,
    ChatHistoryCompactor,
    ChatTurnSummarizer,
    ChatTurnSummary,
    TurnStepBatchSummary,
)
from opendatasci.memory.messages import (
    AgentMessage,
    AgentToAgentMessage,
    TaskMessage,
    UserMessage,
)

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
# ChatTurnSummary
# ---------------------------------------------------------------------------


class TestChatTurnSummary:
    def test_is_llm_digestible(self) -> None:
        assert isinstance(_summary(), LLMDigestibleMixin)

    def test_to_content_includes_all_fields(self) -> None:
        s = _summary(
            user="What is X?",
            agent="X is Y.",
            step_batches=[_step_batch(goal="find X", actions="grepped for X", outcome="found it")],
        )
        content = s.to_content()
        assert "What is X?" in content
        assert "X is Y." in content
        assert "find X" in content
        assert "grepped for X" in content
        assert "found it" in content

    def test_to_content_has_expected_structure(self) -> None:
        content = _summary().to_content()
        assert "<summary_content>" in content
        assert "<user_message>" in content
        assert "<step_batches>" in content
        assert "<batch " in content
        assert "<goal>" in content
        assert "<actions>" in content
        assert "<outcome>" in content
        assert "<key_observations>" in content
        assert "<artifacts>" in content
        assert "<agent_response>" in content

    def test_to_content_handles_no_step_batches(self) -> None:
        content = _summary(step_batches=[]).to_content()
        assert "(no steps)" in content

    def test_to_content_renders_empty_artifacts_as_no_artifacts(self) -> None:
        content = _summary(step_batches=[_step_batch(artifacts=[])]).to_content()
        assert "<artifacts>No artifacts</artifacts>" in content

    def test_to_content_joins_multiple_artifacts(self) -> None:
        content = _summary(
            step_batches=[_step_batch(artifacts=["a.csv: raw data", "b.pkl: trained model"])]
        ).to_content()
        assert "a.csv: raw data; b.pkl: trained model" in content

    def test_to_content_does_not_include_timestamps(self) -> None:
        content = _summary().to_content()
        assert "<summary_metadata>" not in content


# ---------------------------------------------------------------------------
# ChatHistoryCompaction
# ---------------------------------------------------------------------------


class TestChatHistoryCompaction:
    def test_is_llm_digestible(self) -> None:
        c = ChatHistoryCompaction(compacted_at=_TS1, timespan=(_TS1, _TS2), content="folded")
        assert isinstance(c, LLMDigestibleMixin)

    def test_to_content_includes_content(self) -> None:
        c = ChatHistoryCompaction(
            compacted_at=_TS1, timespan=(_TS1, _TS2), content="folded history"
        )
        assert "folded history" in c.to_content()

    def test_to_content_handles_none_timespan(self) -> None:
        c = ChatHistoryCompaction(compacted_at=_TS1, timespan=None, content="x")
        assert "None" in c.to_content()


# ---------------------------------------------------------------------------
# ChatTurnSummarizer (fallback path: no LLM)
# ---------------------------------------------------------------------------


class TestChatTurnSummarizer:
    async def test_fallback_returns_summary_with_text_content(self) -> None:
        s = ChatTurnSummarizer(summarizer_llm=None)
        record = await s.summarize_turn(_completed_turn("the query", "the answer"))
        assert record is not None
        assert record.user_message == "the query"
        assert record.agent_response == "the answer"

    async def test_fallback_has_no_step_batches_without_tool_calls(self) -> None:
        s = ChatTurnSummarizer(summarizer_llm=None)
        record = await s.summarize_turn(_completed_turn())
        assert record.step_batches == []

    async def test_fallback_builds_one_batch_per_tool_call(self) -> None:
        s = ChatTurnSummarizer(summarizer_llm=None)
        turn = [
            UserMessage(content=to_text_content_blocks("q"), created_at=_TS1),
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": {"path": "a.csv"}, "id": "1"},
                    {"name": "read_file", "args": {"path": "b.csv"}, "id": "2"},
                ],
            ),
            ToolMessage(content="contents of a.csv", tool_call_id="1"),
            ToolMessage(content="contents of b.csv", tool_call_id="2"),
            AgentMessage(content="done"),
        ]
        record = await s.summarize_turn(turn)
        assert record is not None
        assert len(record.step_batches) == 2
        assert "read_file" in record.step_batches[0].actions
        assert "a.csv" in record.step_batches[0].actions
        assert record.step_batches[0].outcome == "contents of a.csv"
        assert record.step_batches[1].outcome == "contents of b.csv"
        assert record.step_batches[0].artifacts == []

    async def test_fallback_batch_reports_missing_result(self) -> None:
        s = ChatTurnSummarizer(summarizer_llm=None)
        turn = [
            UserMessage(content=to_text_content_blocks("q"), created_at=_TS1),
            AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}]),
            AgentMessage(content="done"),
        ]
        record = await s.summarize_turn(turn)
        assert record is not None
        assert record.step_batches[0].outcome == "(no result captured)"

    async def test_fallback_shortens_long_calls_and_results(self) -> None:
        # Whole, they would fill a small model's context at every later message.
        call = {"name": "execute", "args": {"command": "c" * 50_000}, "id": "1"}
        turn = [
            UserMessage(content=to_text_content_blocks("q"), created_at=_TS1),
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(content="start" + "x" * 50_000 + "end", tool_call_id="1"),
            AgentMessage(content="done"),
        ]
        record = await ChatTurnSummarizer(summarizer_llm=None).summarize_turn(turn)
        assert record is not None
        [batch] = record.step_batches
        assert batch.actions.startswith("execute(")
        assert batch.outcome.startswith("start") and batch.outcome.endswith("end")
        assert len(record.to_content()) < 3_000

    async def _summarizer_with_mock_structured_llm(self) -> tuple[ChatTurnSummarizer, AsyncMock]:
        from opendatasci.memory.chat_memory import (
            _ChatTurnSummaryOutput,
            _TurnStepBatchSummaryOutput,
        )

        structured_llm = AsyncMock()
        structured_llm.ainvoke = AsyncMock(
            return_value=_ChatTurnSummaryOutput(
                step_batches=[
                    _TurnStepBatchSummaryOutput(
                        goal="g", actions="a", outcome="o", key_observations="k", artifacts=[]
                    )
                ]
            )
        )
        raw_llm = MagicMock()
        raw_llm.with_structured_output = MagicMock(return_value=structured_llm)
        return ChatTurnSummarizer(summarizer_llm=raw_llm), structured_llm

    async def test_skips_llm_when_turn_has_no_tool_calls(self) -> None:
        s, structured_llm = await self._summarizer_with_mock_structured_llm()
        record = await s.summarize_turn(_completed_turn("q", "a"))
        assert record is not None
        assert record.step_batches == []
        structured_llm.ainvoke.assert_not_called()

    async def test_calls_llm_when_turn_has_tool_calls(self) -> None:
        s, structured_llm = await self._summarizer_with_mock_structured_llm()
        turn = [
            UserMessage(content=to_text_content_blocks("q"), created_at=_TS1),
            AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}]),
            ToolMessage(content="result", tool_call_id="1"),
            AgentMessage(content="done"),
        ]
        record = await s.summarize_turn(turn)
        assert record is not None
        structured_llm.ainvoke.assert_called_once()
        assert len(record.step_batches) == 1
        assert record.step_batches[0].goal == "g"

    async def test_raises_for_empty_turn(self) -> None:
        s = ChatTurnSummarizer(summarizer_llm=None)
        with pytest.raises(ValueError, match="empty"):
            await s.summarize_turn([])

    async def test_reads_timestamps_from_turn(self) -> None:
        s = ChatTurnSummarizer(summarizer_llm=None)
        turn = [
            UserMessage(content=to_text_content_blocks("q"), created_at=_TS1),
            AgentMessage(content="a"),
        ]
        record = await s.summarize_turn(turn)
        assert record is not None
        assert record.turn_start_timestamp == _TS1

    @pytest.mark.parametrize("opener", [UserMessage, TaskMessage, AgentToAgentMessage])
    async def test_summarizes_a_turn_whatever_started_it(self, opener: type) -> None:
        s = ChatTurnSummarizer(summarizer_llm=None)
        turn = [
            opener(content=to_text_content_blocks("q"), created_at=_TS1),
            AgentMessage(content="a"),
        ]
        record = await s.summarize_turn(turn)
        assert record is not None
        assert record.turn_start_timestamp == _TS1
        assert (record.user_message, record.agent_response) == ("q", "a")


# ---------------------------------------------------------------------------
# ChatHistoryCompactor
# ---------------------------------------------------------------------------


class TestChatHistoryCompactor:
    async def test_raises_when_nothing_to_compact(self) -> None:
        compactor = ChatHistoryCompactor(llm=None)
        with pytest.raises(ValueError, match="Nothing to compact"):
            await compactor.compact(None, [], [])

    async def test_returns_compaction_with_content(self) -> None:
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="folded summary"))
        compactor = ChatHistoryCompactor(llm=llm)

        result = await compactor.compact(None, [_summary()], [])

        assert isinstance(result, ChatHistoryCompaction)
        assert result.content == "folded summary"
        assert result.timespan is not None

    async def test_keeps_what_the_conversation_started_with(self) -> None:
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="folded"))
        compactor = ChatHistoryCompactor(llm=llm)
        turn = [UserMessage(content=to_text_content_blocks("later?")), AgentMessage(content="a")]

        assert (await compactor.compact(None, [], turn)).first_user_message == "later?"
        first = await compactor.compact(None, [_summary()], turn)
        assert first.first_user_message == _summary().user_message
        again = await compactor.compact(first, [], turn)
        assert again.first_user_message == _summary().user_message

    async def test_compacts_a_turn_started_by_another_agent(self) -> None:
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="folded"))
        turn = [
            AgentToAgentMessage(content=to_text_content_blocks("q"), created_at=_TS1),
            AgentMessage(content="a"),
        ]

        result = await ChatHistoryCompactor(llm=llm).compact(None, [], turn)

        assert result.timespan is not None
        assert result.timespan[0] == _TS1

    async def test_the_users_instructions_end_the_prompt(self) -> None:
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="x"))
        compactor = ChatHistoryCompactor(llm=llm)

        await compactor.compact(None, [_summary()], [], instructions="Keep the churn numbers")

        system = llm.ainvoke.call_args.args[0][0]
        assert system.content.endswith(
            "\n\nCompaction instructions from the user:\n\nKeep the churn numbers"
        )

    @pytest.mark.parametrize("instructions", [None, "", "  \n"])
    async def test_no_instructions_section_without_instructions(
        self, instructions: str | None
    ) -> None:
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="x"))
        compactor = ChatHistoryCompactor(llm=llm)

        await compactor.compact(None, [_summary()], [], instructions=instructions)

        system = llm.ainvoke.call_args.args[0][0]
        assert "Compaction instructions" not in system.content

    async def test_compaction_timespan_spans_all_summaries(self) -> None:
        ts_early = datetime(2024, 1, 1, tzinfo=timezone.utc)
        ts_late = datetime(2024, 12, 31, tzinfo=timezone.utc)
        llm = MagicMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="x"))
        compactor = ChatHistoryCompactor(llm=llm)
        summaries = [
            _summary(ts_start=ts_early, ts_end=_TS1),
            _summary(ts_start=_TS1, ts_end=ts_late),
        ]
        result = await compactor.compact(None, summaries, [])
        assert result.timespan is not None
        assert result.timespan[0] == ts_early
        assert result.timespan[1] == ts_late


async def test_a_turns_summary_keeps_what_the_user_said_after_interrupting_it() -> None:
    first, correction = (
        UserMessage(content=to_text_content_blocks(text)) for text in ("Plot churn", "Only 2026")
    )
    turn = [
        first,
        AIMessage(content="", tool_calls=[{"name": "execute", "args": {}, "id": "1"}]),
        ToolMessage("Interrupted before it finished.", tool_call_id="1"),
        correction,
        AgentMessage(content="Done."),
    ]
    summary = await ChatTurnSummarizer(summarizer_llm=None).summarize_turn(turn)
    assert summary is not None
    assert summary.user_message == "Plot churn\n\nOnly 2026"
