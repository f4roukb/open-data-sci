"""Unit tests for opendatasci.agents.nodes."""

import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from opendatasci._utils.message_utils import get_message_text_content, to_text_content_blocks
from opendatasci.agents.chat_history import ChatHistoryBuilder
from opendatasci.agents.nodes import AgentNode, SynchronizationNode
from opendatasci.agents.states import AgentState
from opendatasci.entities.modes import AgentMode
from opendatasci.memory.messages import AgentMessage, TaskMessage, ToolOutputMessage, UserMessage
from opendatasci.memory.turn_memory import _CompactedAgentLoop
from opendatasci.models.factory import with_retry
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager


def _make_state(messages: list | None = None) -> AgentState:
    return AgentState(
        messages=messages or [UserMessage(content=to_text_content_blocks("question"))]
    )


def _no_system(state):
    return []


def _one_system(state):
    return [SystemMessage(content="system")]


class TestAgentNode:
    def _make_node(self, response: AIMessage | None = None) -> tuple[AgentNode, AsyncMock]:
        if response is None:
            response = AIMessage(content="hello")
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=response)
        node = AgentNode(
            get_llm_with_tools=lambda state: llm,
            build_system_context=_no_system,
            chat_history_builder=None,
        )
        return node, llm

    async def test_ainvoke_returns_messages_key(self) -> None:
        node, _ = self._make_node(response=AIMessage(content="answer"))
        result = await node.ainvoke(_make_state())
        assert "messages" in result
        assert isinstance(result["messages"][0], AgentMessage)
        assert result["messages"][0].content == "answer"

    async def test_ainvoke_calls_llm_with_state_messages(self) -> None:
        node, llm = self._make_node()
        state = _make_state([UserMessage(content=to_text_content_blocks("hi"))])
        await node.ainvoke(state)
        llm.ainvoke.assert_called_once()

    async def test_system_context_prepended_before_history(self) -> None:
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
        node = AgentNode(
            get_llm_with_tools=lambda state: llm,
            build_system_context=_one_system,
            chat_history_builder=None,
        )
        await node.ainvoke(_make_state())
        call_args = llm.ainvoke.call_args[0][0]
        assert isinstance(call_args[0], SystemMessage)
        assert call_args[0].content == "system"

    async def test_history_follows_system_messages(self) -> None:
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
        human = UserMessage(content=to_text_content_blocks("hello"))
        node = AgentNode(
            get_llm_with_tools=lambda state: llm,
            build_system_context=_one_system,
            chat_history_builder=None,
        )
        await node.ainvoke(_make_state([human]))
        call_args = llm.ainvoke.call_args[0][0]
        # The no-builder branch renders UserMessages too — same message, new object.
        assert "hello" in get_message_text_content(call_args[-1])

    async def test_recap_messages_precede_ongoing_turn_messages(self) -> None:
        from opendatasci.agents.chat_history import ChatHistoryBuilder
        from opendatasci.memory.chat_memory import ChatTurnContext

        recap_message = UserMessage(
            content=to_text_content_blocks("[Earlier session summary]\nold stuff")
        )
        inline_turn_message = UserMessage(content=to_text_content_blocks("q"))
        mock_builder = MagicMock(spec=ChatHistoryBuilder)
        mock_builder.build = AsyncMock(
            return_value=ChatTurnContext(
                messages=[recap_message, inline_turn_message],
                turn_summaries=[],
                chat_history_compaction=None,
            )
        )

        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
        node = AgentNode(
            get_llm_with_tools=lambda state: llm,
            build_system_context=_one_system,
            chat_history_builder=mock_builder,
        )

        await node.ainvoke(_make_state())
        sent = llm.ainvoke.call_args[0][0]
        assert len(sent) == 3
        assert isinstance(sent[0], SystemMessage) and sent[0].content == "system"
        assert sent[1] is recap_message
        assert sent[2].content == to_text_content_blocks("q")

    async def test_the_conversations_plan_is_recalled(self) -> None:
        from opendatasci.agents.chat_history import ChatHistoryBuilder
        from opendatasci.memory.chat_memory import ChatTurnContext
        from opendatasci.memory.plans import Plan

        mock_builder = MagicMock(spec=ChatHistoryBuilder)
        mock_builder.build = AsyncMock(
            return_value=ChatTurnContext(
                messages=[], turn_summaries=[], chat_history_compaction=None
            )
        )
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
        node = AgentNode(
            get_llm_with_tools=lambda state: llm,
            build_system_context=_one_system,
            chat_history_builder=mock_builder,
        )
        plan = Plan(content="1. do X")
        await node.ainvoke(AgentState(plan=plan))
        assert mock_builder.build.call_args.kwargs["plan"] == plan

    async def test_build_system_context_called_without_recap_param(self) -> None:
        from opendatasci.agents.chat_history import ChatHistoryBuilder
        from opendatasci.memory.chat_memory import ChatTurnContext

        received_states: list[AgentState] = []

        def capture_system(state):
            received_states.append(state)
            return []

        mock_builder = MagicMock(spec=ChatHistoryBuilder)
        mock_builder.build = AsyncMock(
            return_value=ChatTurnContext(
                messages=[UserMessage(content=to_text_content_blocks("q"))],
                turn_summaries=[],
                chat_history_compaction=None,
            )
        )

        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))
        node = AgentNode(
            get_llm_with_tools=lambda state: llm,
            build_system_context=capture_system,
            chat_history_builder=mock_builder,
        )

        await node.ainvoke(_make_state())
        assert len(received_states) == 1

    async def test_no_turn_summaries_key_without_builder(self) -> None:
        node, _ = self._make_node()
        result = await node.ainvoke(_make_state())
        assert "turn_summaries" not in result

    def test_to_async_callable_returns_callable(self) -> None:
        node, _ = self._make_node()
        fn = node.to_async_callable()
        assert callable(fn)

    async def test_to_async_callable_delegates_to_ainvoke(self) -> None:
        node, _ = self._make_node(response=AIMessage(content="from callable"))
        fn = node.to_async_callable()
        result = await fn(_make_state())
        assert isinstance(result["messages"][0], AgentMessage)
        assert result["messages"][0].content == "from callable"

    async def test_ainvoke_forwards_config_to_llm(self) -> None:
        node, llm = self._make_node()
        config = {"callbacks": [], "tags": ["test"]}
        await node.ainvoke(_make_state(), config=config)
        positional_args = llm.ainvoke.call_args[0]
        assert len(positional_args) == 2
        assert positional_args[1] is config

    async def test_ainvoke_forwards_none_config_when_not_provided(self) -> None:
        node, llm = self._make_node()
        await node.ainvoke(_make_state())
        positional_args = llm.ainvoke.call_args[0]
        assert len(positional_args) == 2
        assert positional_args[1] is None

    async def test_to_async_callable_forwards_config(self) -> None:
        node, llm = self._make_node()
        config = {"callbacks": [], "tags": ["streaming"]}
        fn = node.to_async_callable()
        await fn(_make_state(), config)
        positional_args = llm.ainvoke.call_args[0]
        assert len(positional_args) == 2
        assert positional_args[1] is config

    async def test_to_async_callable_forwards_none_when_config_omitted(self) -> None:
        node, llm = self._make_node()
        fn = node.to_async_callable()
        await fn(_make_state())
        positional_args = llm.ainvoke.call_args[0]
        assert positional_args[1] is None

    async def test_get_llm_with_tools_receives_state(self) -> None:
        received_states: list[AgentState] = []
        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="ok"))

        def get_llm(state: AgentState):
            received_states.append(state)
            return llm

        node = AgentNode(
            get_llm_with_tools=get_llm,
            build_system_context=_no_system,
            chat_history_builder=None,
        )
        state = AgentState(
            messages=[UserMessage(content=to_text_content_blocks("hi"))], mode=AgentMode.PLAN
        )
        await node.ainvoke(state)

        assert len(received_states) == 1
        assert received_states[0].mode is AgentMode.PLAN


# ---------------------------------------------------------------------------
# Compaction — now lives in ChatHistoryBuilder; AgentNode tests verify the
# node honours whatever ChatTurnContext.messages the builder returns.
# ---------------------------------------------------------------------------


class TestAgentNodeWithCompaction:
    """AgentNode passes builder output straight to the LLM — no compaction logic of its own."""

    async def test_node_uses_compacted_messages_from_builder(self) -> None:
        from opendatasci.agents.chat_history import ChatHistoryBuilder
        from opendatasci.memory.chat_memory import ChatTurnContext

        compacted = [UserMessage(content=to_text_content_blocks("compacted summary"))]
        mock_builder = MagicMock(spec=ChatHistoryBuilder)
        mock_builder.build = AsyncMock(
            return_value=ChatTurnContext(
                messages=compacted,
                turn_summaries=[],
                chat_history_compaction=None,
            )
        )

        llm = AsyncMock()
        llm.ainvoke = AsyncMock(return_value=AIMessage(content="done"))
        node = AgentNode(
            get_llm_with_tools=lambda state: llm,
            build_system_context=_no_system,
            chat_history_builder=mock_builder,
        )

        await node.ainvoke(_make_state([UserMessage(content=to_text_content_blocks("original"))]))
        called_messages = llm.ainvoke.call_args[0][0]
        assert called_messages == compacted


# ---------------------------------------------------------------------------
# SynchronizationNode — folds finished background tasks into context mid-turn
# ---------------------------------------------------------------------------


def _make_task_record(summary: str = "s", result: object = "r", status: object = None):
    from opendatasci.tasks.base import BackgroundTaskRecord, BackgroundTaskStatus

    return BackgroundTaskRecord(
        task_id=uuid.uuid4(),
        summary=summary,
        status=status or BackgroundTaskStatus.COMPLETED,
        result=result,
    )


class TestTaskMessageFromRecord:
    def test_completed_task_includes_summary_and_result(self) -> None:
        from opendatasci.tasks.base import BackgroundTaskStatus

        record = _make_task_record(
            summary="my task", result="the answer", status=BackgroundTaskStatus.COMPLETED
        )
        msg = record.to_update_message()
        assert isinstance(msg, TaskMessage)
        text = msg.content[0]["text"]
        assert "my task" in text
        assert "the answer" in text

    def test_failed_task_includes_error(self) -> None:
        from opendatasci.tasks.base import BackgroundTaskRecord, BackgroundTaskStatus

        record = BackgroundTaskRecord(
            task_id=uuid.uuid4(),
            summary="my task",
            status=BackgroundTaskStatus.FAILED,
            error="boom",
        )
        msg = record.to_update_message()
        text = msg.content[0]["text"]
        assert "failed" in text.lower()
        assert "boom" in text

    def test_cancelled_task_reported(self) -> None:
        from opendatasci.tasks.base import BackgroundTaskRecord, BackgroundTaskStatus

        record = BackgroundTaskRecord(
            task_id=uuid.uuid4(), summary="my task", status=BackgroundTaskStatus.CANCELLED
        )
        msg = record.to_update_message()
        assert "cancelled" in msg.content[0]["text"].lower()


class TestSynchronizationNode:
    async def test_drains_agent_messages_without_a_task_manager(self, tmp_path: Path) -> None:
        # Workers have no task manager of their own but still receive messages.
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
        from opendatasci.memory.messages import AgentToAgentMessage

        async with (
            DesktopCrossSessionCommunicationManager(tmp_path).for_agent("worker") as worker,
            DesktopCrossSessionCommunicationManager(tmp_path).for_agent("main") as main,
        ):
            await main.send("stop after the plot", agent_id="worker")
            node = SynchronizationNode(cross_session_manager=worker)
            (message,) = (await node.ainvoke(_make_state()))["messages"]
        assert isinstance(message, AgentToAgentMessage)
        assert "stop after the plot" in message.content[0]["text"]

    async def test_returns_empty_dict_when_nothing_to_drain(self) -> None:
        node = SynchronizationNode(
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        )
        assert await node.ainvoke(_make_state()) == {}

    async def test_drains_and_wraps_records_as_task_messages(self) -> None:
        from opendatasci.tasks.base import BackgroundTaskStatus, BackgroundTaskUpdateKind

        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        await manager.record_task_update(
            uuid.uuid4(),
            BackgroundTaskUpdateKind.COMPLETED,
            summary="mid-turn work",
            status=BackgroundTaskStatus.COMPLETED,
            result="done",
        )
        node = SynchronizationNode(background_task_manager=manager)

        result = await node.ainvoke(_make_state())

        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], TaskMessage)
        assert "mid-turn work" in result["messages"][0].content[0]["text"]
        # The buffer is drained — a second call finds nothing left.
        assert await node.ainvoke(_make_state()) == {}

    async def test_multiple_records_from_different_tasks_all_wrapped(self) -> None:
        from opendatasci.tasks.base import BackgroundTaskStatus, BackgroundTaskUpdateKind

        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        await manager.record_task_update(
            uuid.uuid4(),
            BackgroundTaskUpdateKind.COMPLETED,
            summary="a",
            status=BackgroundTaskStatus.COMPLETED,
            result="r",
        )
        await manager.record_task_update(
            uuid.uuid4(),
            BackgroundTaskUpdateKind.COMPLETED,
            summary="b",
            status=BackgroundTaskStatus.COMPLETED,
            result="r",
        )
        node = SynchronizationNode(background_task_manager=manager)

        result = await node.ainvoke(_make_state())

        assert len(result["messages"]) == 2
        assert all(isinstance(m, TaskMessage) for m in result["messages"])

    async def test_multiple_updates_for_the_same_task_are_merged(self) -> None:
        from opendatasci.tasks.base import BackgroundTaskStatus, BackgroundTaskUpdateKind

        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        task_id = uuid.uuid4()
        await manager.record_task_update(
            task_id,
            BackgroundTaskUpdateKind.COMPLETED,
            summary="a",
            status=BackgroundTaskStatus.COMPLETED,
            result="r",
        )
        # A second update for the same task_id (can't happen for COMPLETED in
        # practice, but exercises the grouping contract other update kinds rely on).
        await manager.record_task_update(
            task_id,
            BackgroundTaskUpdateKind.COMPLETED,
            summary="a",
            status=BackgroundTaskStatus.COMPLETED,
            result="r2",
        )
        node = SynchronizationNode(background_task_manager=manager)

        result = await node.ainvoke(_make_state())

        assert len(result["messages"]) == 1
        assert isinstance(result["messages"][0], TaskMessage)


class TestSynchronizationNodeAgentMessages:
    async def test_delivers_messages_from_other_agents(self, tmp_path: Path) -> None:
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
        from opendatasci.memory.messages import AgentToAgentMessage

        def manager(agent_id: str) -> DesktopCrossSessionCommunicationManager:
            return DesktopCrossSessionCommunicationManager(tmp_path).for_agent(agent_id)

        async with manager("me") as me, manager("other") as other:
            await other.send("done with notes.md", agent_id="me")
            node = SynchronizationNode(
                background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
                cross_session_manager=me,
            )
            result = await node.ainvoke(_make_state())

        (message,) = result["messages"]
        assert isinstance(message, AgentToAgentMessage)
        text = message.content[0]["text"]
        assert "other" in text
        assert "done with notes.md" in text
        assert await node.ainvoke(_make_state()) == {}


class TestSynchronizationNodeToolOutputs:
    async def test_delivers_what_tools_queued_before_the_other_updates(self) -> None:
        from opendatasci.memory.messages import ToolOutputMessage
        from opendatasci.tasks.base import BackgroundTaskStatus, BackgroundTaskUpdateKind
        from opendatasci.tools.base import ToolOutputQueue

        tasks = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        await tasks.record_task_update(
            uuid.uuid4(),
            BackgroundTaskUpdateKind.COMPLETED,
            summary="s",
            status=BackgroundTaskStatus.COMPLETED,
            result="done",
        )
        outputs = ToolOutputQueue()
        screenshot = ToolOutputMessage(content=to_text_content_blocks("screenshot"))
        await outputs.put(screenshot)
        node = SynchronizationNode(background_task_manager=tasks, tool_outputs=outputs)

        first, second = (await node.ainvoke(_make_state()))["messages"]
        assert first is screenshot
        assert isinstance(second, TaskMessage)
        assert await node.ainvoke(_make_state()) == {}


class TestContextOverflow:
    """The model says its context is too long: shrink it and try again."""

    @staticmethod
    def _turn() -> list:
        def step(call_id: str, size: int) -> list:
            call = {"name": "execute", "args": {}, "id": call_id}
            return [
                AgentMessage(content="", tool_calls=[call]),
                ToolMessage("x" * size, tool_call_id=call_id),
            ]

        user = UserMessage(content=to_text_content_blocks("go"))
        return [user, *step("1", 20_000), *step("2", 20_000), *step("3", 20_000)]

    @staticmethod
    def _node(limit: int) -> tuple[AgentNode, MagicMock, list[int]]:
        """A node whose model has a context of *limit* characters, its summarizer,
        and the size of each request the model accepted."""
        accepted: list[int] = []

        def size(messages: list) -> int:
            return sum(len(str(m.content)) for m in messages)

        async def answer(messages: list, config: object = None) -> AIMessage:
            if size(messages) > limit:
                raise RuntimeError("request (429 tokens) exceeds the available context size")
            accepted.append(size(messages))
            return AIMessage(content="ok")

        async def summarize(messages: list) -> _CompactedAgentLoop:
            await answer(messages)
            return _CompactedAgentLoop(content="summary")

        structured = MagicMock()
        structured.ainvoke = AsyncMock(side_effect=summarize)
        builder = ChatHistoryBuilder(
            summarizer_llm=None, loop_compactor_llm=MagicMock(), autocompaction_threshold=250_000
        )
        assert builder._loop_compactor is not None
        builder._loop_compactor._structured_llm = structured
        llm = MagicMock()
        llm.ainvoke = answer
        node = AgentNode(lambda _state: with_retry(llm), _no_system, builder)
        return node, structured, accepted

    async def test_earlier_steps_are_compacted_and_the_call_made_again(self) -> None:
        node, summarizer, accepted = self._node(limit=50_000)
        result = await node.ainvoke(_make_state(self._turn()))
        assert result["messages"][0].content == "ok"
        assert summarizer.ainvoke.await_count == 1
        assert accepted[-1] < 25_000  # the last step is whole

    async def test_the_turns_next_calls_reuse_the_summary(self) -> None:
        node, summarizer, _ = self._node(limit=50_000)
        turn = self._turn()
        await node.ainvoke(_make_state(turn))
        extra = AgentMessage(content="", tool_calls=[{"name": "execute", "args": {}, "id": "4"}])
        await node.ainvoke(_make_state([*turn, extra, ToolMessage("small", tool_call_id="4")]))
        assert summarizer.ainvoke.await_count == 1

    async def test_steps_too_long_to_summarize_at_once_are_done_in_parts(self) -> None:
        node, summarizer, _ = self._node(limit=35_000)
        result = await node.ainvoke(_make_state(self._turn()))
        assert result["messages"][0].content == "ok"
        assert summarizer.ainvoke.await_count == 3  # refused whole, then two halves

    async def test_then_the_last_results_are_cut_until_they_fit(self) -> None:
        turn = self._turn()
        node, _, accepted = self._node(limit=12_000)
        result = await node.ainvoke(_make_state([turn[0], *turn[-2:]]))
        assert result["messages"][0].content == "ok"
        assert accepted[-1] > 5_000  # no shorter than needed

    async def test_what_cannot_fit_fails_with_the_models_error(self) -> None:
        node, _, _ = self._node(limit=1)
        with pytest.raises(RuntimeError, match="available context size"):
            await node.ainvoke(_make_state(self._turn()))


class TestImagesRefused:
    """The model can't view images: it is told so in their place, and the call made again."""

    IMAGE = {"type": "image", "base64": "aGk=", "mime_type": "image/png"}

    @staticmethod
    def _node(error: str = "image input is not supported") -> tuple[AgentNode, AsyncMock]:
        async def answer(messages: list, config: object = None) -> AIMessage:
            if any(
                b["type"] == "image" for m in messages for b in m.content if isinstance(b, dict)
            ):
                raise RuntimeError(error)
            return AIMessage(content="ok")

        llm = AsyncMock()
        llm.ainvoke = AsyncMock(side_effect=answer)
        return AgentNode(lambda _state: llm, _no_system, None), llm

    def _state(self) -> AgentState:
        image = ToolOutputMessage(content=[{"type": "text", "text": "Image a.png"}, self.IMAGE])
        return _make_state([UserMessage(content=to_text_content_blocks("plot it")), image])

    async def test_images_are_replaced_with_a_note_and_the_call_made_again(self) -> None:
        node, llm = self._node()
        result = await node.ainvoke(self._state())
        assert result["messages"][0].content == "ok"
        user, image = llm.ainvoke.await_args.args[0]
        assert "plot it" in get_message_text_content(user)
        assert "Image a.png" in get_message_text_content(image)
        assert "can't view images" in get_message_text_content(image)

    async def test_the_conversation_keeps_its_images(self) -> None:
        # For a model that can view them, if the user switches to one.
        node, _ = self._node()
        state = self._state()
        await node.ainvoke(state)
        assert self.IMAGE in state.messages[1].content

    async def test_other_errors_are_not_retried(self) -> None:
        node, llm = self._node(error="invalid API key")
        with pytest.raises(RuntimeError, match="invalid API key"):
            await node.ainvoke(self._state())
        assert llm.ainvoke.await_count == 1

    async def test_without_images_the_error_is_raised(self) -> None:
        node, llm = self._node()
        llm.ainvoke.side_effect = RuntimeError("image input is not supported")
        with pytest.raises(RuntimeError, match="image input"):
            await node.ainvoke(_make_state())
        assert llm.ainvoke.await_count == 1
