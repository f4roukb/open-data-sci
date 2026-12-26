"""Unit tests for TurnRewinder in opendatasci.agents.turn_memory."""

from unittest.mock import AsyncMock, MagicMock

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci.memory.messages import (
    AgentMessage,
    SkillMessage,
    TaskMessage,
    ToolOutputMessage,
    UserMessage,
)
from opendatasci.memory.turn_memory import AgentLoopCompactor, TurnRewinder, _CompactedAgentLoop
from opendatasci.skills.base import Skill, SkillFile


class TestTurnRewinder:
    def setup_method(self) -> None:
        self.rewinder = TurnRewinder()

    # ------------------------------------------------------------------
    # Empty / no-turn-start cases
    # ------------------------------------------------------------------

    def test_empty_history_returns_empty(self) -> None:
        assert self.rewinder.rewind_last_turn([]) == []

    def test_no_human_message_returns_copy(self) -> None:
        messages = [AgentMessage(content="hello")]
        result = self.rewinder.rewind_last_turn(messages)
        assert result == messages
        assert result is not messages  # must be a copy

    # ------------------------------------------------------------------
    # Single completed turn
    # ------------------------------------------------------------------

    def test_single_turn_drops_all(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("hi")),
            AgentMessage(content="there"),
        ]
        assert self.rewinder.rewind_last_turn(messages) == []

    def test_single_turn_keep_user_message(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("hi")),
            AgentMessage(content="there"),
        ]
        result = self.rewinder.rewind_last_turn(messages, keep_user_message=True)
        assert len(result) == 1
        assert isinstance(result[0], HumanMessage)

    # ------------------------------------------------------------------
    # Multi-turn: only last turn is removed
    # ------------------------------------------------------------------

    def test_two_turns_drops_second_only(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("turn1")),
            AgentMessage(content="resp1"),
            UserMessage(content=to_text_content_blocks("turn2")),
            AgentMessage(content="resp2"),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert len(result) == 2
        assert result[0].content == to_text_content_blocks("turn1")
        assert result[1].content == "resp1"

    def test_two_turns_keep_user_message(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("turn1")),
            AgentMessage(content="resp1"),
            UserMessage(content=to_text_content_blocks("turn2")),
            AgentMessage(content="resp2"),
        ]
        result = self.rewinder.rewind_last_turn(messages, keep_user_message=True)
        assert len(result) == 3
        assert result[-1].content == to_text_content_blocks("turn2")

    # ------------------------------------------------------------------
    # In-progress turn (no final AI response yet)
    # ------------------------------------------------------------------

    def test_in_progress_turn_drops_partial_turn(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("prev")),
            AgentMessage(content="prev_resp"),
            UserMessage(content=to_text_content_blocks("ongoing")),
            AgentMessage(content="", tool_calls=[{"id": "1", "name": "tool", "args": {}}]),
            ToolMessage(content="tool result", tool_call_id="1"),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert len(result) == 2
        assert result[0].content == to_text_content_blocks("prev")
        assert result[1].content == "prev_resp"

    def test_in_progress_turn_keep_user_message(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("prev")),
            AgentMessage(content="prev_resp"),
            UserMessage(content=to_text_content_blocks("ongoing")),
            ToolMessage(content="tool result", tool_call_id="1"),
        ]
        result = self.rewinder.rewind_last_turn(messages, keep_user_message=True)
        assert len(result) == 3
        assert result[-1].content == to_text_content_blocks("ongoing")

    # ------------------------------------------------------------------
    # Turn with intermediate tool messages
    # ------------------------------------------------------------------

    def test_turn_with_tool_messages_removed(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("q")),
            AgentMessage(content="", tool_calls=[{"id": "t1", "name": "search", "args": {}}]),
            ToolMessage(content="result", tool_call_id="t1"),
            AgentMessage(content="final answer"),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert result == []

    # ------------------------------------------------------------------
    # System messages before the turn are preserved
    # ------------------------------------------------------------------

    def test_system_messages_before_turn_are_preserved(self) -> None:
        messages = [
            SystemMessage(content="sys"),
            UserMessage(content=to_text_content_blocks("hi")),
            AgentMessage(content="there"),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert len(result) == 1
        assert isinstance(result[0], SystemMessage)

    # ------------------------------------------------------------------
    # Return value is always a new list (not a view)
    # ------------------------------------------------------------------

    def test_returns_new_list(self) -> None:
        messages = [
            UserMessage(content=to_text_content_blocks("a")),
            AgentMessage(content="b"),
            UserMessage(content=to_text_content_blocks("c")),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert result is not messages

    def test_no_human_message_returns_new_list(self) -> None:
        messages = [AgentMessage(content="x")]
        result = self.rewinder.rewind_last_turn(messages)
        assert result is not messages

    # ------------------------------------------------------------------
    # Batched openers: TaskMessage(s) + UserMessage in one opener
    # ------------------------------------------------------------------

    def test_task_message_in_opener_is_kept_by_default(self) -> None:
        messages = [
            TaskMessage(content=to_text_content_blocks("worker result")),
            UserMessage(content=to_text_content_blocks("hi")),
            AgentMessage(content="there"),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert len(result) == 1
        assert isinstance(result[0], TaskMessage)

    def test_task_message_in_opener_is_kept_with_keep_user_message(self) -> None:
        messages = [
            TaskMessage(content=to_text_content_blocks("worker result")),
            UserMessage(content=to_text_content_blocks("hi")),
            AgentMessage(content="there"),
        ]
        result = self.rewinder.rewind_last_turn(messages, keep_user_message=True)
        assert len(result) == 2
        assert isinstance(result[0], TaskMessage)
        assert isinstance(result[1], UserMessage)

    def test_task_only_opener_is_kept(self) -> None:
        messages = [
            TaskMessage(content=to_text_content_blocks("worker result")),
            AgentMessage(content="there"),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert len(result) == 1
        assert isinstance(result[0], TaskMessage)

    def test_task_message_in_ongoing_opener_is_kept(self) -> None:
        messages = [
            TaskMessage(content=to_text_content_blocks("worker result")),
            UserMessage(content=to_text_content_blocks("ongoing")),
            AgentMessage(content="", tool_calls=[{"id": "1", "name": "tool", "args": {}}]),
            ToolMessage(content="tool result", tool_call_id="1"),
        ]
        result = self.rewinder.rewind_last_turn(messages)
        assert len(result) == 1
        assert isinstance(result[0], TaskMessage)


def test_rewinds_the_whole_turn_when_a_tool_showed_an_image_in_it() -> None:
    """What a tool leaves for the model is a HumanMessage, but never opens a turn."""
    text = [{"type": "text", "text": "x"}]
    earlier = [UserMessage(content=text), AgentMessage(content="hi")]
    turn = [
        UserMessage(content=text),
        AgentMessage(content="", tool_calls=[{"name": "view_image", "args": {}, "id": "1"}]),
        ToolMessage("ok", tool_call_id="1"),
        ToolOutputMessage(content=text),
        AgentMessage(content="done"),
    ]
    assert TurnRewinder().rewind_last_turn([*earlier, *turn]) == earlier
    assert TurnRewinder().rewind_last_turn([*earlier, *turn], keep_user_message=True) == [
        *earlier,
        turn[0],
    ]


def test_rewinds_the_whole_turn_when_a_skill_was_loaded_in_it() -> None:
    """A loaded skill is a HumanMessage, but never opens a turn."""
    text = [{"type": "text", "text": "x"}]
    earlier = [UserMessage(content=text), AgentMessage(content="hi")]
    turn = [
        UserMessage(content=text),
        AgentMessage(content="", tool_calls=[{"name": "load_skill", "args": {}, "id": "1"}]),
        ToolMessage("ok", tool_call_id="1"),
        SkillMessage.of(Skill(name="alpha", content="body")),
        AgentMessage(content="done"),
    ]
    assert TurnRewinder().rewind_last_turn([*earlier, *turn]) == earlier


class TestAgentLoopCompactorKeepsLoadedSkills:
    """Compacting a turn's steps must not lose the skill the agent is following."""

    @staticmethod
    def _step(call_id: str, name: str = "execute") -> list:
        return [
            AgentMessage(content="", tool_calls=[{"name": name, "args": {}, "id": call_id}]),
            ToolMessage("ok", tool_call_id=call_id),
        ]

    @staticmethod
    def _compactor() -> AgentLoopCompactor:
        llm = MagicMock()
        structured = MagicMock()
        structured.ainvoke = AsyncMock(return_value=_CompactedAgentLoop(content="steps"))
        llm.with_structured_output.return_value = structured
        compactor = AgentLoopCompactor(llm=llm)
        compactor._structured_llm = structured
        return compactor

    async def test_the_latest_skill_and_its_file_follow_the_user_message(self) -> None:
        old_skill = SkillMessage.of(Skill(name="alpha", content="a"))
        old_file = SkillMessage.of(SkillFile(skill="alpha", path="r.md", content="f"))
        skill = SkillMessage.of(Skill(name="beta", content="b"))
        file = SkillMessage.of(SkillFile(skill="beta", path="s.md", content="g"))
        user = UserMessage(content=[{"type": "text", "text": "go"}])
        last = self._step("9")
        turn = [
            user,
            *self._step("1", "load_skill"), old_skill, old_file,
            *self._step("2", "load_skill"), skill,
            *self._step("3"),
            *self._step("4", "load_skill"), file,
            *last,
        ]  # fmt: skip
        compacted = await self._compactor().compact(turn)
        assert compacted[:3] == [user, skill, file]
        assert "steps" in str(compacted[3].content)
        assert compacted[4:] == last

    async def test_what_the_user_said_later_in_the_turn_is_kept(self) -> None:
        user, correction = (
            UserMessage(content=[{"type": "text", "text": text}]) for text in ("go", "only 2026")
        )
        turn = [user, *self._step("1"), correction, *self._step("2"), *self._step("3")]
        compacted = await self._compactor().compact(turn)
        assert compacted[:2] == [user, correction]

    async def test_a_file_of_a_replaced_skill_is_dropped(self) -> None:
        file = SkillMessage.of(SkillFile(skill="alpha", path="r.md", content="f"))
        skill = SkillMessage.of(Skill(name="beta", content="b"))
        user = UserMessage(content=[{"type": "text", "text": "go"}])
        turn = [
            user,
            *self._step("1", "load_skill"), file,
            *self._step("2", "load_skill"), skill,
            *self._step("3"),
        ]  # fmt: skip
        compacted = await self._compactor().compact(turn)
        assert compacted[:2] == [user, skill]
        assert file not in compacted

    async def test_a_skill_in_the_kept_last_step_is_not_repeated(self) -> None:
        user = UserMessage(content=[{"type": "text", "text": "go"}])
        skill = SkillMessage.of(Skill(name="beta", content="b"))
        turn = [user, *self._step("1"), *self._step("2", "load_skill"), skill]
        compacted = await self._compactor().compact(turn)
        assert compacted.count(skill) == 1
