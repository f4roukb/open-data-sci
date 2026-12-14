"""Unit tests for opendatasci.agents.agents."""

import asyncio
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, ConfigDict

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci.agents.agents import Agent, Invocation
from opendatasci.agents.chat_history import ChatHistoryBuilder
from opendatasci.agents.states import AgentState
from opendatasci.agents.workers import SUBAGENT_TAG, WorkerAgent
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.integrations.base import BaseMCPServerStore
from opendatasci.memory.chat_memory import ChatTurnSummary
from opendatasci.memory.messages import (
    AgentMessage,
    AgentToAgentMessage,
    MessageOrigin,
    TaskMessage,
    UserMessage,
)
from opendatasci.memory.plans import Plan
from opendatasci.sandbox.base import BaseStatelessSandboxFactory
from opendatasci.skills import BaseSkillStore
from opendatasci.skills.base import Skill
from opendatasci.tasks.desktop import DesktopBackgroundTaskManager
from opendatasci.tools.mcp import MCPServerSpec, MCPTool
from tests.unit.notebooks.test_desktop import FakeKernels

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_sandbox() -> MagicMock:
    sb = MagicMock()
    sb.execute_python = AsyncMock()
    sb.execute_command = AsyncMock()
    return sb


def _make_mock_factory(sandbox: MagicMock | None = None) -> tuple[MagicMock, MagicMock]:
    """Return ``(factory, sandbox)`` where factory.create() yields the sandbox."""
    if sandbox is None:
        sandbox = _make_mock_sandbox()

    factory = MagicMock(spec=BaseStatelessSandboxFactory)

    @asynccontextmanager
    async def _create(*_args: object, **_kwargs: object) -> AsyncIterator[MagicMock]:
        yield sandbox

    factory.create = _create
    return factory, sandbox


def _make_mock_llm() -> MagicMock:
    """Return a MagicMock LLM with distinct bound instances per bind_tools call."""
    llm = MagicMock()
    llm.bind_tools.side_effect = lambda _tools: MagicMock()
    llm.ainvoke = AsyncMock(return_value=AIMessage(content=""))
    return llm


def _seed_messages(agent: Agent, messages: list) -> None:
    """Seed messages into the agent's graph state via the real checkpointer."""
    agent.graph.update_state(agent._graph_config, {"messages": messages})


def _get_messages(agent: Agent) -> list:
    """Read the current messages from the agent's graph state."""
    return agent.graph.get_state(agent._graph_config).values.get("messages", [])


def _get_state_value(agent: Agent, key: str, default: object = None) -> object:
    """Read an arbitrary field from the agent's graph state."""
    return agent.graph.get_state(agent._graph_config).values.get(key, default)


@asynccontextmanager
async def _make_agent_ctx(
    context_store: BaseContextStore | None = None,
    skill_store: BaseSkillStore | None = None,
    sandbox: MagicMock | None = None,
) -> AsyncIterator[Agent]:
    """Async context manager that yields a fully set-up ``Agent`` with mocked deps."""
    workspace = MagicMock()
    workspace.get_reference.return_value = "/tmp/fake_workspace"

    factory, mock_sandbox = _make_mock_factory(sandbox)
    if sandbox is None:
        sandbox = mock_sandbox

    mock_llm = _make_mock_llm()

    with (
        patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
        patch("opendatasci.agents.agents.create_execution_mode_tools", return_value=[]),
        patch("opendatasci.agents.agents.create_model", return_value=mock_llm),
        patch("opendatasci.agents.agents.create_secondary_model", return_value=mock_llm),
    ):
        agent = Agent(
            workspace=workspace,
            sandbox_factory=factory,
            context_store=context_store or DesktopContextStore(Path("/tmp/fake_workspace")),
            skill_store=skill_store or MagicMock(spec=BaseSkillStore),
            background_task_manager=DesktopBackgroundTaskManager(),
            session_id="test-session",
            tenant_id="test-tenant",
            config=OpenDataSciConfig(),
            checkpointer=MemorySaver(),
        )
        async with agent:
            yield agent


@asynccontextmanager
async def _agent_with_overrides_ctx(**kwargs: object) -> AsyncIterator[Agent]:
    """Build an agent passing arbitrary keyword overrides to the constructor."""
    workspace = MagicMock()
    workspace.get_reference.return_value = "/tmp/fake_workspace"

    factory, _sandbox = _make_mock_factory()
    mock_llm = _make_mock_llm()
    builtin_tools = kwargs.pop("builtin_tools", [])
    create_tools = kwargs.pop("create_tools", MagicMock(return_value=builtin_tools))

    with (
        patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
        patch("opendatasci.agents.agents.create_execution_mode_tools", new=create_tools),
        patch("opendatasci.agents.agents.create_model", return_value=mock_llm),
        patch("opendatasci.agents.agents.create_secondary_model", return_value=mock_llm),
    ):
        agent = Agent(
            workspace=workspace,
            sandbox_factory=kwargs.pop("sandbox_factory", factory),
            context_store=kwargs.pop(
                "context_store", DesktopContextStore(Path("/tmp/fake_workspace"))
            ),
            skill_store=kwargs.pop("skill_store", MagicMock(spec=BaseSkillStore)),
            background_task_manager=kwargs.pop(  # type: ignore[arg-type]
                "background_task_manager", DesktopBackgroundTaskManager()
            ),
            session_id=kwargs.pop("session_id", "test-session"),  # type: ignore[arg-type]
            tenant_id=kwargs.pop("tenant_id", "test-tenant"),  # type: ignore[arg-type]
            config=kwargs.pop("config", OpenDataSciConfig()),  # type: ignore[arg-type]
            checkpointer=kwargs.pop("checkpointer", MemorySaver()),  # type: ignore[arg-type]
            **kwargs,
        )
        async with agent:
            yield agent


class _AsyncOnlySaver(MemorySaver):
    """A checkpointer that, like a remote one (DynamoDB), must only be used
    asynchronously: a synchronous call would block the event loop."""

    def get_tuple(self, config: Any) -> Any:
        raise AssertionError("checkpoint read synchronously")

    def list(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("checkpoints listed synchronously")

    def put(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("checkpoint written synchronously")

    def put_writes(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("checkpoint written synchronously")

    async def aget_tuple(self, config: Any) -> Any:
        return MemorySaver.get_tuple(self, config)

    async def alist(self, *args: Any, **kwargs: Any) -> Any:
        for item in MemorySaver.list(self, *args, **kwargs):
            yield item

    async def aput(self, *args: Any, **kwargs: Any) -> Any:
        return MemorySaver.put(self, *args, **kwargs)

    async def aput_writes(self, *args: Any, **kwargs: Any) -> None:
        MemorySaver.put_writes(self, *args, **kwargs)


class TestAsyncCheckpointing:
    """The agent only reaches its checkpointer asynchronously."""

    async def test_a_turn_its_state_and_its_maintenance(self) -> None:
        async with _agent_with_overrides_ctx(checkpointer=_AsyncOnlySaver()) as agent:
            agent._llm_with_tools.ainvoke = AsyncMock(return_value=AIMessage(content="answer"))
            events = [event async for event in agent.astream(Invocation.from_text("hello"))]
            assert any(type(event).__name__ == "ResponseEvent" for event in events)

            assert await agent.is_user_input_required() is False
            assert await agent.is_approval_required() is False
            with pytest.raises(RuntimeError, match="no interrupt"):
                async for _ in agent.resume_with_input("x"):
                    pass

            agent._llm.ainvoke = AsyncMock(return_value=AIMessage(content="compact summary"))
            assert await agent.compact_chat_history() == "compact summary"

            agent._llm_with_tools.ainvoke = AsyncMock(return_value=AIMessage(content="again"))
            [event async for event in agent.astream(Invocation.from_text("hello again"))]
            await agent.rewind_turn()


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------


class TestAgentInit:
    async def test_creates_chat_history_builder(self) -> None:
        async with _make_agent_ctx() as agent:
            assert isinstance(agent._chat_history_builder, ChatHistoryBuilder)

    async def test_messages_empty_on_fresh_session(self) -> None:
        async with _make_agent_ctx() as agent:
            assert _get_messages(agent) == []

    async def test_disabled_tools_are_left_out(self) -> None:
        builtin = [
            StructuredTool.from_function(lambda: "", name=n, description=n)
            for n in ("execute", "grep")
        ]
        config = OpenDataSciConfig(disabled_tools=["grep"])
        async with _agent_with_overrides_ctx(builtin_tools=builtin, config=config) as agent:
            assert [t.name for t in agent._tools] == ["execute"]
            assert agent.builtin_tools == {"execute": "execute", "grep": "grep"}

    async def test_notebook_tools_only_in_notebook_mode(self, tmp_path: Path) -> None:
        builtin = [
            StructuredTool.from_function(lambda: "", name=n, description=n)
            for n in ("execute", "execute_notebook_cell", "exit_notebook_mode", "read_file")
        ]
        async with _agent_with_overrides_ctx(builtin_tools=builtin) as agent:
            assert [t.name for t in agent._tools_in_default_mode] == ["execute", "read_file"]
            assert [t.name for t in agent._tools_in_notebook_mode] == [
                "execute_notebook_cell",
                "exit_notebook_mode",
                "read_file",
            ]

    async def test_notebook_kernels_close_with_the_agent(self, tmp_path: Path) -> None:
        manager = FakeKernels(tmp_path)
        await manager.run_cell("a", await manager.edit_cell("a", "1"))
        async with _agent_with_overrides_ctx(notebook_manager=manager):
            pass
        assert manager.kernels["a.ipynb"].closed

    async def test_agent_id_is_short_and_set_on_creation(self) -> None:
        async with _agent_with_overrides_ctx() as agent:
            assert len(agent.agent_id) == 8
        async with _agent_with_overrides_ctx(agent_id="a1b2c3d4") as agent:
            assert agent.agent_id == "a1b2c3d4"

    async def test_messaging_uses_the_agents_id(self, tmp_path: Path) -> None:
        from opendatasci.communication import AgentType
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

        workspace = DesktopCrossSessionCommunicationManager(tmp_path)
        async with (
            _agent_with_overrides_ctx(agent_id="main", cross_session_manager=workspace) as agent,
            workspace.for_agent("other") as other,
        ):
            assert agent.cross_session_manager.agent_id == "main"  # type: ignore[union-attr]
            (info,) = await other.list_agents()
            assert (info.agent_id, info.agent_type) == ("main", AgentType.AGENT)

    async def test_sandbox_is_created_for_the_workspace_reference(self) -> None:
        # Passed as is, so an s3:// URI reaches a cloud sandbox intact.
        received: list[object] = []
        factory = MagicMock(spec=BaseStatelessSandboxFactory)

        @asynccontextmanager
        async def _create(workspace: str | None = None) -> AsyncIterator[MagicMock]:
            received.append(workspace)
            yield _make_mock_sandbox()

        factory.create = _create
        async with _agent_with_overrides_ctx(sandbox_factory=factory):
            assert received == ["/tmp/fake_workspace"]

    async def test_task_manager_property_exposes_shared_manager(self) -> None:
        from opendatasci.tasks.base import BackgroundTaskManagerBase

        async with _make_agent_ctx() as agent:
            assert isinstance(agent.task_manager, BackgroundTaskManagerBase)
            assert agent.task_manager is agent._background_task_manager

    async def test_task_manager_property_returns_explicit_override(self) -> None:
        from opendatasci.tasks.desktop import DesktopBackgroundTaskManager

        explicit_manager = DesktopBackgroundTaskManager()
        async with _agent_with_overrides_ctx(background_task_manager=explicit_manager) as agent:
            assert agent.task_manager is explicit_manager


# ---------------------------------------------------------------------------
# Conversation management
# ---------------------------------------------------------------------------


class TestAgentConversation:
    async def test_clear_chat_history_removes_all_messages(self) -> None:
        async with _make_agent_ctx() as agent:
            _seed_messages(
                agent,
                [UserMessage(content=to_text_content_blocks("hello")), AgentMessage(content="hi")],
            )
            await agent.clear_chat_history()
            assert _get_messages(agent) == []

    async def test_clear_chat_history_no_op_when_empty(self) -> None:
        async with _make_agent_ctx() as agent:
            await agent.clear_chat_history()
            assert _get_messages(agent) == []

    async def test_clear_chat_history_empties_memory(self) -> None:

        _dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        async with _make_agent_ctx() as agent:
            agent.graph.update_state(
                agent._graph_config,
                {
                    "turn_summaries": [
                        ChatTurnSummary(
                            turn_start_timestamp=_dt,
                            turn_end_timestamp=_dt,
                            user_message="q",
                            step_batches=[],
                            agent_response="a",
                        )
                    ]
                },
            )
            await agent.clear_chat_history()
            assert _get_state_value(agent, "turn_summaries", []) == []

    async def test_clear_chat_history_drops_unfinished_pending_summary(self) -> None:
        """A background summarization still running when /clear fires must be discarded."""
        async with _make_agent_ctx() as agent:
            never_completes: asyncio.Future = asyncio.get_event_loop().create_future()

            async def _hang_forever(_messages: list) -> ChatTurnSummary:
                await never_completes  # never resolved — simulates an in-flight summary
                raise AssertionError("should have been cancelled before completing")

            builder = agent._chat_history_builder
            builder._summarizer.summarize_turn = _hang_forever  # type: ignore[method-assign]
            builder.schedule_turn_summarization(
                [UserMessage(content=to_text_content_blocks("q")), AgentMessage(content="a")]
            )
            pending_task = builder._pending_task
            assert pending_task is not None and not pending_task.done()

            await agent.clear_chat_history()
            await asyncio.sleep(0)  # let the cancellation actually propagate into the task

            assert pending_task.cancelled()
            assert builder._pending_task is None
            assert _get_state_value(agent, "turn_summaries", []) == []

    async def test_clear_chat_history_deletes_the_sessions_checkpoints(self) -> None:
        """The session keeps its id; its conversation is deleted, not abandoned."""
        checkpointer = MemorySaver()
        async with _agent_with_overrides_ctx(checkpointer=checkpointer) as agent:
            _seed_messages(
                agent,
                [UserMessage(content=to_text_content_blocks("hello")), AgentMessage(content="hi")],
            )
            await agent.clear_chat_history()
            assert checkpointer.get_tuple(agent._graph_config) is None
            assert _get_messages(agent) == []

    async def test_clear_chat_history_resets_mode_flags_and_skills(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.update_state(
                agent._graph_config,
                {
                    "is_plan_mode": True,
                    "is_self_review_mode": True,
                    "is_notebook_mode": True,
                    "active_skills": [],
                    "active_skill_files": [],
                },
            )
            await agent.clear_chat_history()
            assert _get_state_value(agent, "is_plan_mode", False) is False
            assert _get_state_value(agent, "is_self_review_mode", False) is False
            assert _get_state_value(agent, "is_notebook_mode", False) is False
            assert _get_state_value(agent, "active_skills", []) == []
            assert _get_state_value(agent, "active_skill_files", []) == []

    async def test_clear_chat_history_drops_the_plan(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.update_state(agent._graph_config, {"plan": Plan(content="1. do X")})
            await agent.clear_chat_history()
            assert _get_state_value(agent, "plan", None) is None

    async def test_compact_chat_history_returns_placeholder_for_empty_history(self) -> None:
        async with _make_agent_ctx() as agent:
            result = await agent.compact_chat_history()
            assert "no conversation" in result.lower()

    async def test_compact_chat_history_returns_placeholder_when_only_ongoing_turn_present(
        self,
    ) -> None:
        async with _make_agent_ctx() as agent:
            _seed_messages(
                agent,
                [
                    UserMessage(content=to_text_content_blocks("q")),
                    AgentMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}]),
                ],
            )
            result = await agent.compact_chat_history()
            assert "no conversation" in result.lower()

    async def test_compact_chat_history_folds_turn_summaries_into_one_record(self) -> None:

        _dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        async with _make_agent_ctx() as agent:
            agent.graph.update_state(
                agent._graph_config,
                {
                    "turn_summaries": [
                        ChatTurnSummary(
                            turn_start_timestamp=_dt,
                            turn_end_timestamp=_dt,
                            user_message="question one",
                            step_batches=[],
                            agent_response="answer one",
                        ),
                        ChatTurnSummary(
                            turn_start_timestamp=_dt,
                            turn_end_timestamp=_dt,
                            user_message="question two",
                            step_batches=[],
                            agent_response="answer two",
                        ),
                    ]
                },
            )
            agent._llm.ainvoke = AsyncMock(return_value=AIMessage(content="compact summary"))
            result = await agent.compact_chat_history()
            assert result == "compact summary"
            assert _get_state_value(agent, "turn_summaries", []) == []
            compaction = _get_state_value(agent, "chat_history_compaction")
            assert compaction is not None
            assert compaction.content == "compact summary"

    async def test_compact_chat_history_follows_the_users_instructions(self) -> None:
        _dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        async with _make_agent_ctx() as agent:
            summary = ChatTurnSummary(
                turn_start_timestamp=_dt,
                turn_end_timestamp=_dt,
                user_message="question",
                step_batches=[],
                agent_response="answer",
            )
            agent.graph.update_state(agent._graph_config, {"turn_summaries": [summary]})
            agent._llm.ainvoke = AsyncMock(return_value=AIMessage(content="compact summary"))

            await agent.compact_chat_history(instructions="Keep the AUC")

            system = agent._llm.ainvoke.call_args.args[0][0]
            assert system.content.endswith("Compaction instructions from the user:\n\nKeep the AUC")

    async def test_compact_chat_history_wipes_ongoing_turn_messages(self) -> None:

        _dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        async with _make_agent_ctx() as agent:
            _seed_messages(
                agent, [UserMessage(content=to_text_content_blocks("q")), AgentMessage(content="a")]
            )
            agent.graph.update_state(
                agent._graph_config,
                {
                    "turn_summaries": [
                        ChatTurnSummary(
                            turn_start_timestamp=_dt,
                            turn_end_timestamp=_dt,
                            user_message="old",
                            step_batches=[],
                            agent_response="ans",
                        )
                    ]
                },
            )
            agent._llm.ainvoke = AsyncMock(return_value=AIMessage(content="summary"))
            await agent.compact_chat_history()
            # Compaction has the same effect on messages as clear_chat_history.
            assert _get_messages(agent) == []

    async def test_compact_chat_history_folds_existing_compaction_summary_too(self) -> None:

        _dt = datetime(2024, 1, 1, tzinfo=timezone.utc)
        async with _make_agent_ctx() as agent:
            agent.graph.update_state(
                agent._graph_config,
                {
                    "turn_summaries": [
                        ChatTurnSummary(
                            turn_start_timestamp=_dt,
                            turn_end_timestamp=_dt,
                            user_message="",
                            step_batches=[],
                            agent_response="earlier summary",
                        ),
                        ChatTurnSummary(
                            turn_start_timestamp=_dt,
                            turn_end_timestamp=_dt,
                            user_message="q2",
                            step_batches=[],
                            agent_response="a2",
                        ),
                    ],
                },
            )
            agent._llm.ainvoke = AsyncMock(return_value=AIMessage(content="compact summary"))
            result = await agent.compact_chat_history()
            assert result == "compact summary"
            assert _get_state_value(agent, "turn_summaries", []) == []
            compaction = _get_state_value(agent, "chat_history_compaction")
            assert compaction is not None
            assert compaction.content == "compact summary"

    async def test_compact_chat_history_after_real_graph_turn(self) -> None:
        """Regression: after a turn that ran through the graph, the maintenance
        ``update_state`` in compact is attributed to the ``agent`` node, so the
        conditional router runs on the emptied message list and must not crash.
        Seeding state directly (as the other tests do) never exercises this path.
        """
        async with _make_agent_ctx() as agent:
            agent._llm_with_tools.ainvoke = AsyncMock(return_value=AIMessage(content="answer"))
            events = [event async for event in agent.astream(Invocation.from_text("hello"))]
            assert any(type(event).__name__ == "ResponseEvent" for event in events)

            agent._llm.ainvoke = AsyncMock(return_value=AIMessage(content="compact summary"))
            result = await agent.compact_chat_history()

            assert result == "compact summary"
            assert _get_messages(agent) == []
            # The graph must be left idle, not with a phantom pending node.
            assert agent.graph.get_state(agent._graph_config).next == ()

    async def test_rewind_turn_after_real_graph_turn(self) -> None:
        """Regression: same routing crash as compact, via rewind_turn — removing
        the whole completed turn empties ``messages`` before the router runs."""
        async with _make_agent_ctx() as agent:
            agent._llm_with_tools.ainvoke = AsyncMock(return_value=AIMessage(content="answer"))
            events = [event async for event in agent.astream(Invocation.from_text("hello"))]
            assert any(type(event).__name__ == "ResponseEvent" for event in events)

            await agent.rewind_turn()

            assert _get_messages(agent) == []
            assert agent.graph.get_state(agent._graph_config).next == ()

    async def test_rewind_turn_removes_incomplete_turn(self) -> None:
        async with _make_agent_ctx() as agent:
            _seed_messages(
                agent,
                [
                    AgentMessage(content="prev"),
                    UserMessage(content=to_text_content_blocks("interrupted")),
                ],
            )
            await agent.rewind_turn()
            remaining = _get_messages(agent)
            assert len(remaining) == 1
            assert isinstance(remaining[0], AIMessage)

    async def test_rewind_turn_empty_messages_is_noop(self) -> None:
        async with _make_agent_ctx() as agent:
            await agent.rewind_turn()
            assert _get_messages(agent) == []

    async def test_rewind_turn_removes_completed_turn(self) -> None:
        async with _make_agent_ctx() as agent:
            _seed_messages(
                agent, [UserMessage(content=to_text_content_blocks("q")), AgentMessage(content="a")]
            )
            await agent.rewind_turn()
            assert _get_messages(agent) == []

    async def test_rewind_turn_single_human_message_empties_history(self) -> None:
        async with _make_agent_ctx() as agent:
            _seed_messages(agent, [UserMessage(content=to_text_content_blocks("only message"))])
            await agent.rewind_turn()
            assert _get_messages(agent) == []

    async def test_rewind_turn_preserves_earlier_turns(self) -> None:
        async with _make_agent_ctx() as agent:
            _seed_messages(
                agent,
                [
                    UserMessage(content=to_text_content_blocks("q1")),
                    AgentMessage(content="a1"),
                    UserMessage(content=to_text_content_blocks("interrupted")),
                ],
            )
            await agent.rewind_turn()
            remaining = _get_messages(agent)
            assert len(remaining) == 2
            assert remaining[0].content == to_text_content_blocks("q1")
            assert remaining[1].content == "a1"


# ---------------------------------------------------------------------------
# Constructor — explicit-dependency branches
# ---------------------------------------------------------------------------


class TestAgentExplicitDependencies:
    async def test_explicit_context_store_used_as_is(self) -> None:
        explicit_store = DesktopContextStore(Path("/tmp/fake_workspace"))
        async with _agent_with_overrides_ctx(context_store=explicit_store) as agent:
            assert agent._context_store is explicit_store

    async def test_explicit_tools_used_as_is(self) -> None:
        from langchain_core.tools import StructuredTool

        sentinel_tool = StructuredTool.from_function(
            func=lambda: "x",
            name="custom_tool",
            description="a custom tool",
        )
        async with _agent_with_overrides_ctx(tools=[sentinel_tool]) as agent:
            assert agent._tools == [sentinel_tool]


# ---------------------------------------------------------------------------
# _get_active_llm_with_tools — mode dispatch
# ---------------------------------------------------------------------------


class TestActiveLlmWithToolsDispatch:
    async def test_normal_mode_returns_full_binding(self) -> None:
        async with _make_agent_ctx() as agent:
            assert agent._get_active_llm_with_tools(AgentState()) is agent._llm_with_tools

    async def test_plan_mode_returns_plan_binding(self) -> None:
        async with _make_agent_ctx() as agent:
            assert (
                agent._get_active_llm_with_tools(AgentState(is_plan_mode=True))
                is agent._llm_with_tools_plan
            )

    async def test_notebook_mode_returns_notebook_binding(self) -> None:
        async with _make_agent_ctx() as agent:
            assert (
                agent._get_active_llm_with_tools(AgentState(is_notebook_mode=True))
                is agent._llm_with_tools_notebook
            )

    async def test_computer_use_mode_returns_computer_use_binding(self) -> None:
        async with _make_agent_ctx() as agent:
            assert (
                agent._get_active_llm_with_tools(AgentState(is_computer_use_mode=True))
                is agent._llm_with_tools_computer_use
            )

    async def test_self_review_mode_takes_priority_over_plan_mode(self) -> None:
        async with _make_agent_ctx() as agent:
            assert (
                agent._get_active_llm_with_tools(
                    AgentState(is_plan_mode=True, is_self_review_mode=True)
                )
                is agent._llm_with_tools_self_review
            )


# ---------------------------------------------------------------------------
# astream() — end-to-end through the orchestrator
# ---------------------------------------------------------------------------


class TestAgentAstream:
    def _wire_astream_mocks(
        self,
        agent: Agent,
        stream_events: list,
    ):
        """Replace graph.astream_events and AgentTurnStreamProcessor so astream
        yields a controlled sequence of AgentStreamEvents.

        Returns a context manager that activates the processor patch; tests must
        use it with ``with self._wire_astream_mocks(...):``."""
        from opendatasci.streaming.events import MessageEvent

        final_ai = AIMessage(content="final-explanation")
        # The first event is always the final AIMessage (captured as "message"),
        # followed by the caller-supplied stream events (forwarded to the caller).
        events_to_produce = [
            MessageEvent(message=final_ai),
            *stream_events,
        ]
        event_queue = list(events_to_produce)

        # Capture kwargs so the session_id test can inspect them
        captured: list[dict] = []
        captured_inputs: list = []

        async def fake_astream_events(state, **kwargs):
            captured.append(kwargs)
            captured_inputs.append(state)
            # Persist the turn's messages so the final AIMessage (read from the
            # checkpointed state at finalization) can be recovered.
            agent.graph.update_state(
                agent._graph_config,
                {"messages": [UserMessage(content=to_text_content_blocks("q")), final_ai]},
            )
            for _ in events_to_produce:
                yield {}

        agent.graph.astream_events = fake_astream_events  # type: ignore[attr-defined]
        agent._astream_captured = captured  # expose for tests
        agent._astream_inputs_captured = captured_inputs  # expose graph_input for tests

        mock_processor = MagicMock()
        mock_processor.process_event.side_effect = lambda _: (
            [event_queue.pop(0)] if event_queue else []
        )

        agent._context_store.prune = MagicMock()

        return patch(
            "opendatasci.agents.agents.AgentTurnStreamProcessor", return_value=mock_processor
        )

    async def test_astream_emits_response_event_at_end(self) -> None:
        from opendatasci.streaming.events import TokenEvent

        upstream = [TokenEvent(content="hi")]
        async with _make_agent_ctx() as agent:
            with self._wire_astream_mocks(agent, upstream):
                events = [ev async for ev in agent.astream(Invocation.from_text("hello"))]
        assert events[-1].type == "response"
        assert events[-1].content == "final-explanation"

    async def test_astream_yields_orchestrator_events_in_order(self) -> None:
        from opendatasci.streaming.events import TokenEvent

        upstream = [
            TokenEvent(content="a"),
            TokenEvent(content="b"),
        ]
        async with _make_agent_ctx() as agent:
            with self._wire_astream_mocks(agent, upstream):
                events = [ev async for ev in agent.astream(Invocation.from_text("q"))]
        prefix = [(e.type, e.content) for e in events[:-1]]
        assert prefix == [("token", "a"), ("token", "b")]

    async def test_astream_runs_in_the_sessions_conversation(self) -> None:
        from opendatasci.streaming.events import TokenEvent

        upstream = [TokenEvent(content="x")]
        async with _make_agent_ctx() as agent:
            with self._wire_astream_mocks(agent, upstream):
                [ev async for ev in agent.astream(Invocation.from_text("q"))]

        config = agent._astream_captured[0]["config"]
        assert config["configurable"] == agent._graph_config["configurable"]

    async def test_agents_of_one_session_share_its_conversation(self) -> None:
        """A stateless replica picks the conversation up from the session id alone."""
        checkpointer = MemorySaver()
        async with (
            _agent_with_overrides_ctx(checkpointer=checkpointer, session_id="s") as first,
            _agent_with_overrides_ctx(checkpointer=checkpointer, session_id="s") as second,
            _agent_with_overrides_ctx(checkpointer=checkpointer, session_id="t") as other,
        ):
            _seed_messages(first, [UserMessage(content=to_text_content_blocks("hello"))])
            assert len(_get_messages(second)) == 1
            assert _get_messages(other) == []

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            (("a", "s"), ("b", "s")),  # same session id, another tenant
            (("a/b", "c"), ("a", "b/c")),  # ids that would join to the same string
        ],
    )
    async def test_conversations_are_kept_per_tenant(
        self, a: tuple[str, str], b: tuple[str, str]
    ) -> None:
        # A session id that reached another tenant (a bug, a guess) finds nothing there.
        async with (
            _agent_with_overrides_ctx(tenant_id=a[0], session_id=a[1]) as first,
            _agent_with_overrides_ctx(tenant_id=b[0], session_id=b[1]) as second,
        ):
            assert (
                first._graph_config["configurable"]["thread_id"]
                != second._graph_config["configurable"]["thread_id"]
            )

    async def test_a_clear_during_a_turn_is_not_undone_by_it(self) -> None:
        """The TUI stops a running turn on /clear, but the turn may still write once more."""
        scheduled: list[list] = []
        async with _make_agent_ctx() as agent:
            agent._chat_history_builder.schedule_turn_summarization = (  # type: ignore[method-assign]
                lambda messages: scheduled.append(messages)
            )
            with self._wire_astream_mocks(agent, []):

                async def clear_then_write(state, **kwargs):
                    await agent.clear_chat_history()
                    agent.graph.update_state(  # the turn's late checkpoint write
                        agent._graph_config,
                        {"messages": [UserMessage(content=to_text_content_blocks("q"))]},
                    )
                    yield {}

                agent.graph.astream_events = clear_then_write  # type: ignore[attr-defined]
                events = [ev async for ev in agent.astream(Invocation.from_text("q"))]
            assert _get_messages(agent) == []
        assert scheduled == []
        assert events == []

    async def test_astream_schedules_summarization_at_end(self) -> None:
        from opendatasci.streaming.events import TokenEvent

        scheduled: list[list] = []

        upstream = [TokenEvent(content="x")]
        async with _make_agent_ctx() as agent:
            agent._chat_history_builder.schedule_turn_summarization = (  # type: ignore[method-assign]
                lambda messages: scheduled.append(messages)
            )
            with self._wire_astream_mocks(agent, upstream):
                async for _ in agent.astream(Invocation.from_text("q")):
                    pass

        assert len(scheduled) == 1
        assert any(isinstance(m, HumanMessage) for m in scheduled[0])


# ---------------------------------------------------------------------------
# is_user_input_required() / astream() / resume_with_input() / resume_with_approval()
# ---------------------------------------------------------------------------


def _fake_state_snapshot(intr_value: object | None) -> MagicMock:
    """Build a fake ``StateSnapshot`` carrying at most one pending interrupt."""
    snapshot = MagicMock()
    if intr_value is None:
        snapshot.tasks = []
        return snapshot
    interrupt_obj = MagicMock()
    interrupt_obj.value = intr_value
    task = MagicMock()
    task.interrupts = [interrupt_obj]
    snapshot.tasks = [task]
    return snapshot


def _input_interrupt_value() -> dict:
    from opendatasci.agents.interrupts import InterruptKind

    return {
        "kind": InterruptKind.INPUT_REQUIRED,
        "question": "Pick one?",
        "choices": ["a", "b"],
    }


_INPUT_INTERRUPT_VALUE = _input_interrupt_value()


def _approval_interrupt_value() -> dict:
    from opendatasci.agents.interrupts import InterruptKind

    return {
        "kind": InterruptKind.APPROVAL_REQUIRED,
        "command": "rm -rf /tmp/x",
        "description": "Deletes a temp file.",
        "heads_up": "",
    }


class TestAgentIsUserInputRequired:
    async def test_false_when_idle(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(return_value=_fake_state_snapshot(None))
            assert await agent.is_user_input_required() is False

    async def test_true_when_input_interrupt_pending(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(
                return_value=_fake_state_snapshot(_INPUT_INTERRUPT_VALUE)
            )
            assert await agent.is_user_input_required() is True

    async def test_true_when_approval_interrupt_pending(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(
                return_value=_fake_state_snapshot(_approval_interrupt_value())
            )
            assert await agent.is_user_input_required() is True


class TestAgentIsApprovalRequired:
    @pytest.mark.parametrize(
        ("interrupt", "expected"),
        [(None, False), (_INPUT_INTERRUPT_VALUE, False), (_approval_interrupt_value(), True)],
    )
    async def test_only_a_pending_approval(self, interrupt: Any, expected: bool) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(return_value=_fake_state_snapshot(interrupt))
            assert await agent.is_approval_required() is expected


class TestAgentAstreamRaisesOnInterrupt:
    async def test_astream_raises_when_input_interrupt_pending(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(
                return_value=_fake_state_snapshot(_INPUT_INTERRUPT_VALUE)
            )
            with pytest.raises(RuntimeError):
                async for _ in agent.astream(Invocation.from_text("hello")):
                    pass

    async def test_astream_raises_when_approval_interrupt_pending(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(
                return_value=_fake_state_snapshot(_approval_interrupt_value())
            )
            with pytest.raises(RuntimeError):
                async for _ in agent.astream(Invocation.from_text("hello")):
                    pass


class TestAgentResumeMethods:
    async def test_resume_with_input_raises_when_nothing_pending(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(return_value=_fake_state_snapshot(None))
            with pytest.raises(RuntimeError):
                async for _ in agent.resume_with_input("answer"):
                    pass

    async def test_resume_with_approval_raises_when_nothing_pending(self) -> None:
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(return_value=_fake_state_snapshot(None))
            with pytest.raises(RuntimeError):
                async for _ in agent.resume_with_approval(True):
                    pass

    async def test_resume_with_input_raises_when_approval_pending(self) -> None:
        """Calling the free-text resume while an approval is pending must fail loud."""
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(
                return_value=_fake_state_snapshot(_approval_interrupt_value())
            )
            with pytest.raises(RuntimeError):
                async for _ in agent.resume_with_input("yes"):
                    pass

    async def test_resume_with_approval_raises_when_input_pending(self) -> None:
        """Calling the approval resume while a free-text question is pending must fail loud."""
        async with _make_agent_ctx() as agent:
            agent.graph.aget_state = AsyncMock(
                return_value=_fake_state_snapshot(_INPUT_INTERRUPT_VALUE)
            )
            with pytest.raises(RuntimeError):
                async for _ in agent.resume_with_approval(True):
                    pass


# ---------------------------------------------------------------------------
# Task-manager-owned context injection (turn-start + mid-turn)
# ---------------------------------------------------------------------------


class TestPrepareBatchMessages:
    def test_task_origin_item_renders_as_task_message(self) -> None:
        item = Invocation.from_text("externally drained", origin=MessageOrigin.TASK)
        messages = Agent._prepare_batch_messages([item])
        assert len(messages) == 1
        assert isinstance(messages[0], TaskMessage)

    def test_user_origin_item_renders_as_user_message(self) -> None:
        item = Invocation.from_text("hi", origin=MessageOrigin.USER)
        messages = Agent._prepare_batch_messages([item])
        assert len(messages) == 1
        assert isinstance(messages[0], UserMessage)

    def test_items_render_in_the_order_given(self) -> None:
        items = [
            Invocation.from_text("task result", origin=MessageOrigin.TASK),
            Invocation.from_text("user text", origin=MessageOrigin.USER),
        ]
        messages = Agent._prepare_batch_messages(items)
        assert [type(m) for m in messages] == [TaskMessage, UserMessage]

    def test_empty_list_yields_no_messages(self) -> None:
        assert Agent._prepare_batch_messages([]) == []

    def test_agent_origin_item_renders_as_agent_to_agent_message(self) -> None:
        item = Invocation.from_text("from another agent", origin=MessageOrigin.AGENT)
        (message,) = Agent._prepare_batch_messages([item])
        assert isinstance(message, AgentToAgentMessage)

    def test_unrecognized_origin_raises(self) -> None:
        item = Invocation.from_text("x", origin=MessageOrigin.HARNESS)
        with pytest.raises(ValueError):
            Agent._prepare_batch_messages([item])


class TestAstreamDoesNotAutoDrainTaskManagerAtTurnStart:
    """Turn-start delivery is now entirely the caller's responsibility (via a
    TASK-origin Invocation) — astream() itself never touches task_manager, so
    the only internal draining left is the mid-turn SynchronizationNode."""

    async def test_pending_task_updates_are_left_untouched(self) -> None:
        from opendatasci.streaming.events import TokenEvent
        from opendatasci.tasks.base import BackgroundTaskStatus, BackgroundTaskUpdateKind
        from opendatasci.tasks.desktop import DesktopBackgroundTaskManager

        manager = DesktopBackgroundTaskManager()
        await manager.record_task_update(
            uuid.uuid4(),
            BackgroundTaskUpdateKind.COMPLETED,
            summary="background work",
            status=BackgroundTaskStatus.COMPLETED,
            result="r",
        )

        upstream = [TokenEvent(content="x")]
        async with _agent_with_overrides_ctx(background_task_manager=manager) as agent:
            with TestAgentAstream()._wire_astream_mocks(agent, upstream):
                async for _ in agent.astream(Invocation.from_text("hello")):
                    pass

            graph_input = agent._astream_inputs_captured[0]
            messages = graph_input["messages"]
            assert len(messages) == 1
            assert isinstance(messages[0], UserMessage)
            # Nothing was drained — still sitting in the manager's own buffer.
            assert manager.has_task_updates() is True

    async def test_no_finished_tasks_yields_only_user_message(self) -> None:
        from opendatasci.streaming.events import TokenEvent

        upstream = [TokenEvent(content="x")]
        async with _make_agent_ctx() as agent:
            with TestAgentAstream()._wire_astream_mocks(agent, upstream):
                async for _ in agent.astream(Invocation.from_text("hello")):
                    pass

            graph_input = agent._astream_inputs_captured[0]
            messages = graph_input["messages"]
            assert len(messages) == 1
            assert isinstance(messages[0], UserMessage)


class TestAstreamOriginTaggedInvocations:
    """A caller that already drained its own task manager (e.g. one backed by
    an external queue/broker, where draining is a real network round trip)
    can build ``Invocation``s tagged ``origin=MessageOrigin.TASK`` itself and
    pass them straight into astream() through the normal *invocation*
    parameter, instead of the agent having to expose a second channel."""

    async def test_task_origin_invocation_renders_as_task_message(self) -> None:
        from opendatasci.streaming.events import TokenEvent

        upstream = [TokenEvent(content="x")]
        async with _make_agent_ctx() as agent:
            with TestAgentAstream()._wire_astream_mocks(agent, upstream):
                task_item = Invocation.from_text(
                    "externally drained work", origin=MessageOrigin.TASK
                )
                async for _ in agent.astream(task_item):
                    pass

            graph_input = agent._astream_inputs_captured[0]
            messages = graph_input["messages"]
            assert len(messages) == 1
            assert isinstance(messages[0], TaskMessage)
            assert "externally drained work" in messages[0].content[0]["text"]

    async def test_task_origin_and_user_origin_items_both_render_correctly(self) -> None:
        from opendatasci.streaming.events import TokenEvent

        upstream = [TokenEvent(content="x")]
        async with _make_agent_ctx() as agent:
            with TestAgentAstream()._wire_astream_mocks(agent, upstream):
                items = [
                    Invocation.from_text("externally drained work", origin=MessageOrigin.TASK),
                    Invocation.from_text("hello", origin=MessageOrigin.USER),
                ]
                async for _ in agent.astream(items):
                    pass

            graph_input = agent._astream_inputs_captured[0]
            messages = graph_input["messages"]
            assert len(messages) == 2
            assert isinstance(messages[0], TaskMessage)
            assert isinstance(messages[1], UserMessage)


# ===========================================================================
# WorkerAgent (opendatasci.agents.agents.WorkerAgent)
# ===========================================================================


class _EmptyToolSchema(BaseModel):
    """A real (field-less) pydantic schema so ToolNode's schema introspection
    (``_get_state_args``/``_get_store_arg``) terminates instead of recursing on a
    bare Mock."""


def _make_tool(name: str, return_value: object = "ok result") -> MagicMock:
    """Build a BaseTool-shaped mock accepted by langgraph's ``ToolNode``.

    ``ToolNode`` only treats objects as tools when ``isinstance(t, BaseTool)``,
    invokes them as ``tool.ainvoke({**call, "type": "tool_call"}, config)``, and
    requires a ``ToolMessage`` (or ``Command``) back.  ``spec=BaseTool`` makes the
    ``isinstance`` check pass while keeping ``.ainvoke`` a settable/observable
    mock; ``get_input_schema`` returns a real empty model so ToolNode's
    construction-time introspection does not recurse.
    """
    tool = MagicMock(spec=BaseTool)
    tool.name = name
    tool.get_input_schema = MagicMock(return_value=_EmptyToolSchema)

    async def _ainvoke(call: dict, config: object = None, **_: object) -> ToolMessage:
        return ToolMessage(content=str(return_value), tool_call_id=call.get("id", "tc1"))

    tool.ainvoke = AsyncMock(side_effect=_ainvoke)
    return tool


class _AnyArgs(BaseModel):
    """Permissive schema so a tool accepts whatever args a tool-call carries."""

    model_config = ConfigDict(extra="allow")


def _make_real_tool(name: str, return_value: str = "ok result") -> StructuredTool:
    """A genuine ``StructuredTool`` so it participates in ``astream_events`` and
    emits ``on_tool_start``/``on_tool_end`` (needed to exercise the worker's
    ``on_event`` callback path)."""

    async def _arun(**_: object) -> str:
        return return_value

    return StructuredTool(name=name, description="test tool", args_schema=_AnyArgs, coroutine=_arun)


def _make_agent(
    tools: list | None = None,
    llm_responses: list | None = None,
) -> tuple[WorkerAgent, AsyncMock]:
    """Create a WorkerAgent with a mocked LLM."""
    if tools is None:
        tools = []
    mock_llm = MagicMock()
    mock_bound = AsyncMock()
    if llm_responses:
        mock_bound.ainvoke = AsyncMock(side_effect=llm_responses)
    else:
        mock_bound.ainvoke = AsyncMock(return_value=AIMessage(content="done"))
    mock_llm.bind_tools.return_value = mock_bound

    with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
        agent = WorkerAgent(tools=tools, llm=mock_llm)

    return agent, mock_bound


class TestWorkerAgentIdentity:
    def test_agent_id_is_short_and_set_on_creation(self) -> None:
        agent, _ = _make_agent()
        assert len(agent.agent_id) == 8
        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            assert WorkerAgent(tools=[], llm=MagicMock(), agent_id="w1").agent_id == "w1"

    async def test_listed_as_a_worker_and_messageable_while_it_runs(self, tmp_path: Path) -> None:
        from opendatasci.communication import AgentType
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

        seen: dict[str, object] = {}
        async with DesktopCrossSessionCommunicationManager(tmp_path).for_agent("main") as main:

            async def _respond(*_: object, **__: object) -> AIMessage:
                (info,) = await main.list_agents()
                seen["listed"] = (info.agent_id, info.agent_type)
                return AIMessage(content="done")

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value.ainvoke = _respond
            worker = WorkerAgent(tools=[], llm=mock_llm, agent_id="w1", cross_session_manager=main)
            assert await worker.ainvoke("task", "prompt") == "done"
            (tools,), _ = mock_llm.bind_tools.call_args
            assert {"list_agents", "message_agent"} <= {t.name for t in tools}
            assert seen["listed"] == ("w1", AgentType.WORKER)
            assert await main.list_agents() == []  # withdrawn once it finishes

    async def test_system_prompt_names_the_worker_and_its_parent(self, tmp_path: Path) -> None:
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

        async with DesktopCrossSessionCommunicationManager(tmp_path).for_agent("main") as main:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value.ainvoke = AsyncMock(
                return_value=AIMessage(content="done")
            )
            worker = WorkerAgent(tools=[], llm=mock_llm, agent_id="w1", cross_session_manager=main)
            await worker.ainvoke("task", "base prompt")
        messages = mock_llm.bind_tools.return_value.ainvoke.await_args.args[0]
        system_prompt = str(messages[0].content)
        assert "base prompt" in system_prompt
        assert "`w1`" in system_prompt and "`main`" in system_prompt

    async def test_no_messaging_prompt_without_a_manager(self) -> None:
        agent, bound = _make_agent()
        await agent.ainvoke("task", "base prompt")
        messages = bound.ainvoke.await_args.args[0]
        assert "Other Agents" not in str(messages[0].content)


class TestWorkerAgentRun:
    async def test_returns_string_response(self) -> None:
        agent, _ = _make_agent(llm_responses=[AIMessage(content="final answer")])
        result = await agent.ainvoke("task", "system prompt")
        assert result == "final answer"

    async def test_handles_list_text_content(self) -> None:
        response = AIMessage(
            content=[
                {"type": "text", "text": "part1"},
                {"type": "text", "text": "part2"},
            ]
        )
        agent, _ = _make_agent(llm_responses=[response])
        result = await agent.ainvoke("task", "system")
        assert "part1" in result
        assert "part2" in result

    async def test_handles_list_string_parts(self) -> None:
        response = AIMessage(content=["string block"])
        agent, _ = _make_agent(llm_responses=[response])
        result = await agent.ainvoke("task", "system")
        assert "string block" in result

    async def test_handles_non_string_content(self) -> None:
        response = AIMessage(content="42")
        agent, _ = _make_agent(llm_responses=[response])
        result = await agent.ainvoke("task", "system")
        assert result == "42"

    async def test_calls_tool_and_continues(self) -> None:
        tool = _make_tool("my_tool", "tool output")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {"x": 1}, "id": "tc1"}],
            ),
            AIMessage(content="final after tool"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        result = await agent.ainvoke("task", "system")
        assert result == "final after tool"
        tool.ainvoke.assert_called_once()
        call_dict = tool.ainvoke.call_args.args[0]
        assert call_dict["args"]["x"] == 1

    async def test_unknown_tool_returns_error_message_to_llm(self) -> None:
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "nonexistent_tool", "args": {}, "id": "tc1"}],
            ),
            AIMessage(content="handled unknown tool"),
        ]
        agent, mock_bound = _make_agent(llm_responses=responses)
        result = await agent.ainvoke("task", "system")
        assert result == "handled unknown tool"
        # Verify the LLM was called twice (tool call + final response)
        assert mock_bound.ainvoke.call_count == 2

    async def test_tool_failure_is_caught_and_reported(self) -> None:
        tool = _make_tool("bad_tool")
        tool.ainvoke = AsyncMock(side_effect=RuntimeError("tool exploded"))
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "bad_tool", "args": {}, "id": "tc1"}],
            ),
            AIMessage(content="recovered from failure"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        result = await agent.ainvoke("task", "system")
        assert result == "recovered from failure"

    async def test_tool_result_passed_back_to_llm(self) -> None:
        tool = _make_tool("read_tool", "file contents here")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "read_tool", "args": {}, "id": "tc1"}],
            ),
            AIMessage(content="done"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        await agent.ainvoke("task", "system")
        # Second call to ainvoke should receive the ToolMessage
        second_call_messages = mock_bound.ainvoke.call_args_list[1][0][0]
        assert any(isinstance(m, ToolMessage) for m in second_call_messages)

    async def test_budget_exceeded_raises(self) -> None:
        tool = _make_tool("my_tool", "result")

        # A fresh AIMessage per call (unique auto id) so add_messages appends
        # rather than dedup-replaces, letting the loop hit the recursion limit.
        def _always_tool_call(*_a: object, **_k: object) -> AIMessage:
            return AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {}, "id": "tc1"}],
            )

        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=_always_tool_call)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        # GraphRecursionError subclasses RecursionError -> RuntimeError.
        with pytest.raises(RuntimeError):
            await agent.ainvoke("task", "system")


class TestWorkerAgentCallbacks:
    async def test_on_event_fired_for_tool_call(self) -> None:
        tool = _make_real_tool("my_tool", "result")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {"a": "b"}, "id": "tc1"}],
            ),
            AIMessage(content="done"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        events: list[tuple] = []

        def on_event(event_type: str, content: str, metadata: dict | None) -> None:
            events.append((event_type, content, metadata))

        await agent.ainvoke("task", "system", on_event=on_event)

        event_types = [e[0] for e in events]
        assert "task_tool_call" in event_types
        assert "task_tool_result" in event_types

    async def test_on_event_tool_call_includes_args_preview(self) -> None:
        tool = _make_real_tool("my_tool")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {"key": "value"}, "id": "tc1"}],
            ),
            AIMessage(content="done"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        events: list[tuple] = []
        await agent.ainvoke("task", "system", on_event=lambda t, c, m: events.append((t, c, m)))

        tool_call_event = next(e for e in events if e[0] == "task_tool_call")
        assert "args_preview" in tool_call_event[2]

    async def test_on_event_tool_result_success_flag(self) -> None:
        tool = _make_real_tool("my_tool", "success output")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {}, "id": "tc1"}],
            ),
            AIMessage(content="done"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        events: list[tuple] = []
        await agent.ainvoke("task", "system", on_event=lambda t, c, m: events.append((t, c, m)))

        result_event = next(e for e in events if e[0] == "task_tool_result")
        assert result_event[2]["success"] is True

    async def test_on_event_not_called_without_tool_calls(self) -> None:
        agent, _ = _make_agent(llm_responses=[AIMessage(content="direct answer")])
        events: list = []
        await agent.ainvoke("task", "system", on_event=lambda t, c, m: events.append(t))
        assert events == []

    async def test_no_on_event_runs_without_error(self) -> None:
        tool = _make_tool("my_tool")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {}, "id": "tc1"}],
            ),
            AIMessage(content="done"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        result = await agent.ainvoke("task", "system")
        assert result == "done"


class TestWorkerAgentSubagentTagging:
    """Worker LLM and tool invocations must carry the SUBAGENT_TAG so the main
    agent's astream_events stream can filter their nested events out.
    """

    @staticmethod
    def _config_tags(call_args) -> list[str]:
        config = call_args.kwargs.get("config") or (
            call_args.args[1] if len(call_args.args) > 1 else None
        )
        if not config:
            return []
        return list(config.get("tags") or [])

    async def test_llm_ainvoke_tagged_with_subagent_tag(self) -> None:
        agent, mock_bound = _make_agent(llm_responses=[AIMessage(content="answer")])
        await agent.ainvoke("task", "system")
        assert mock_bound.ainvoke.call_count == 1
        tags = self._config_tags(mock_bound.ainvoke.call_args)
        assert SUBAGENT_TAG in tags

    async def test_llm_ainvoke_tagged_across_multiple_steps(self) -> None:
        tool = _make_tool("my_tool", "tool output")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {"x": 1}, "id": "tc1"}],
            ),
            AIMessage(content="final"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        await agent.ainvoke("task", "system")
        assert mock_bound.ainvoke.call_count == 2
        for call in mock_bound.ainvoke.call_args_list:
            assert SUBAGENT_TAG in self._config_tags(call)

    async def test_tool_ainvoke_tagged_with_subagent_tag(self) -> None:
        tool = _make_tool("my_tool", "tool output")
        responses = [
            AIMessage(
                content="",
                tool_calls=[{"name": "my_tool", "args": {"x": 1}, "id": "tc1"}],
            ),
            AIMessage(content="done"),
        ]
        mock_llm = MagicMock()
        mock_bound = AsyncMock()
        mock_bound.ainvoke = AsyncMock(side_effect=responses)
        mock_llm.bind_tools.return_value = mock_bound

        with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
            agent = WorkerAgent(tools=[tool], llm=mock_llm)

        await agent.ainvoke("task", "system")
        tool.ainvoke.assert_called_once()
        tags = self._config_tags(tool.ainvoke.call_args)
        assert SUBAGENT_TAG in tags


class TestWorkerAgentMessagesOut:
    async def test_messages_out_populated_after_run(self) -> None:
        agent, _ = _make_agent(llm_responses=[AIMessage(content="answer")])
        messages_out: list = []
        await agent.ainvoke("task", "system", messages_out=messages_out)
        # At minimum: SystemMessage, HumanMessage, AIMessage
        assert len(messages_out) >= 3

    async def test_messages_out_none_does_not_raise(self) -> None:
        agent, _ = _make_agent(llm_responses=[AIMessage(content="answer")])
        result = await agent.ainvoke("task", "system", messages_out=None)
        assert result == "answer"


def _has_cache_marker(content: object) -> bool:
    """Return True if a SystemMessage carries an Anthropic or Bedrock cache marker."""
    if not isinstance(content, list):
        return False
    return any(isinstance(b, dict) and ("cache_control" in b or "cachePoint" in b) for b in content)


def _extract_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)


def _make_agent_with_provider(
    provider: str,
    llm_responses: list | None = None,
) -> tuple[WorkerAgent, AsyncMock]:
    """Build a WorkerAgent wired to a specific provider config, with a mocked LLM."""
    if llm_responses is None:
        llm_responses = [AIMessage(content="done")]
    mock_llm = MagicMock()
    mock_bound = AsyncMock()
    mock_bound.ainvoke = AsyncMock(side_effect=llm_responses)
    mock_llm.bind_tools.return_value = mock_bound
    config = OpenDataSciConfig(provider=provider)  # type: ignore[arg-type]
    with patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x):
        agent = WorkerAgent(tools=[], config=config, llm=mock_llm)
    return agent, mock_bound


class TestWorkerAgentSystemPromptCaching:
    """The worker mirrors SystemPromptBuilder's caching contract.

    Same invariants: base prompt always cached, skill (when the session has
    one) sits immediately after the base prompt and is also cached. Total
    cache markers per request: 1 without a skill, 2 with a skill.
    """

    @pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
    async def test_base_prompt_carries_cache_marker(self, provider: str) -> None:
        agent, _ = _make_agent_with_provider(provider)
        messages_out: list = []
        await agent.ainvoke("task", "worker base prompt", messages_out=messages_out)
        # The base SystemMessage is first.
        assert _has_cache_marker(messages_out[0].content)
        assert "worker base prompt" in _extract_text(messages_out[0].content)

    @pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
    async def test_skill_message_immediately_after_base_and_cached(self, provider: str) -> None:
        agent, _ = _make_agent_with_provider(provider)
        messages_out: list = []
        await agent.ainvoke(
            "task",
            "worker base prompt",
            messages_out=messages_out,
            initial_active_skills=[Skill(name="skill", content="worker skill body")],
        )

        # messages_out = [base, skill, HumanMessage(task), AIMessage(done)]
        assert "worker base prompt" in _extract_text(messages_out[0].content)
        assert "worker skill body" in _extract_text(messages_out[1].content)
        assert _has_cache_marker(messages_out[1].content)

    @pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
    async def test_exactly_one_cache_marker_without_skill(self, provider: str) -> None:
        agent, _ = _make_agent_with_provider(provider)
        messages_out: list = []
        await agent.ainvoke("task", "worker base", messages_out=messages_out)
        # Only SystemMessages can carry cache markers — count them.
        marked = [m for m in messages_out if hasattr(m, "content") and _has_cache_marker(m.content)]
        assert len(marked) == 1

    @pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
    async def test_exactly_two_cache_markers_with_skill(self, provider: str) -> None:
        agent, _ = _make_agent_with_provider(provider)
        messages_out: list = []
        await agent.ainvoke(
            "task",
            "worker base",
            messages_out=messages_out,
            initial_active_skills=[Skill(name="skill", content="skill body")],
        )
        marked = [m for m in messages_out if hasattr(m, "content") and _has_cache_marker(m.content)]
        assert len(marked) == 2

    async def test_session_without_skill_keeps_single_cache_marker(self) -> None:
        agent, _ = _make_agent_with_provider("anthropic")
        messages_out: list = []
        await agent.ainvoke(
            "task",
            "worker base",
            messages_out=messages_out,
            initial_active_skills=[],
        )
        marked = [m for m in messages_out if hasattr(m, "content") and _has_cache_marker(m.content)]
        assert len(marked) == 1

    @pytest.mark.parametrize("provider", ["openai", "gemini", "ollama", "openai_compatible_server"])
    async def test_non_breakpoint_providers_use_plain_strings(self, provider: str) -> None:
        # Providers with server-side automatic caching get plain-string content
        # for both base and skill so the prefix stays byte-identical.
        agent, _ = _make_agent_with_provider(provider)
        messages_out: list = []
        await agent.ainvoke(
            "task",
            "worker base",
            messages_out=messages_out,
            initial_active_skills=[Skill(name="skill", content="skill body")],
        )
        assert isinstance(messages_out[0].content, str)
        assert isinstance(messages_out[1].content, str)
        assert messages_out[1].content == "skill body"


# ---------------------------------------------------------------------------
# MCP servers
# ---------------------------------------------------------------------------


class _Servers(BaseMCPServerStore):
    def __init__(self, *servers: MCPServerSpec, error: Exception | None = None) -> None:
        self.servers = list(servers)
        self.error = error

    async def list_servers(self) -> list[MCPServerSpec]:
        if self.error is not None:
            raise self.error
        return list(self.servers)


class TestMCPServers:
    async def test_tools_come_from_the_injected_store(self) -> None:
        store = _Servers(MCPServerSpec(name="a", url="http://a"))
        with patch(
            "opendatasci.agents.agents.discover_mcp_tools", AsyncMock(return_value=[])
        ) as discover:
            async with _agent_with_overrides_ctx(mcp_server_store=store):
                pass
        discover.assert_awaited_once_with(store.servers)

    async def test_the_store_is_asked_again_every_turn(self) -> None:
        store = _Servers(MCPServerSpec(name="a", url="http://a"))
        with patch(
            "opendatasci.agents.agents.discover_mcp_tools", AsyncMock(return_value=[])
        ) as discover:
            async with _agent_with_overrides_ctx(mcp_server_store=store) as agent:
                store.servers.append(MCPServerSpec(name="b", url="http://b"))
                await agent._discover_mcp_tools()
        assert discover.await_args_list[-1].args == (store.servers,)

    async def test_new_mcp_tools_reach_every_mode(self) -> None:
        store = _Servers(MCPServerSpec(name="a", url="http://a"))
        found = MagicMock(spec=MCPTool)
        found.name, found.server = "lookup", store.servers[0]
        with patch(
            "opendatasci.agents.agents.discover_mcp_tools", AsyncMock(return_value=[])
        ) as discover:
            async with _agent_with_overrides_ctx(mcp_server_store=store) as agent:
                discover.return_value = [found]
                with patch.object(agent, "_build_graph"):  # a mock tool can't be graphed
                    await agent._discover_mcp_tools()
                for tools in (
                    agent._tools_in_default_mode,
                    agent._tools_in_plan_mode,
                    agent._tools_in_self_review_mode,
                    agent._tools_in_notebook_mode,
                ):
                    assert "lookup" in {tool.name for tool in tools}

    async def test_a_server_turned_off_in_a_mode_leaves_it_next_turn(self) -> None:
        server = MCPServerSpec(name="a", url="http://a")
        store = _Servers(server)

        def lookup(spec: MCPServerSpec) -> MagicMock:
            tool = MagicMock(spec=MCPTool)
            tool.name, tool.server = "lookup", spec
            return tool

        with patch(
            "opendatasci.agents.agents.discover_mcp_tools", AsyncMock(return_value=[])
        ) as discover:
            async with _agent_with_overrides_ctx(mcp_server_store=store) as agent:
                with patch.object(agent, "_build_graph"):  # a mock tool can't be graphed
                    discover.return_value = [lookup(server)]
                    await agent._discover_mcp_tools()
                    off = server.model_copy(update={"enable_in_plan_mode": False})
                    discover.return_value = [lookup(off)]
                    await agent._discover_mcp_tools()
                assert "lookup" in {tool.name for tool in agent._tools_in_default_mode}
                assert "lookup" not in {tool.name for tool in agent._tools_in_plan_mode}

    async def test_a_failing_store_leaves_the_agent_without_mcp_tools(self) -> None:
        store = _Servers(error=RuntimeError("S3 down"))
        with patch("opendatasci.agents.agents.discover_mcp_tools", AsyncMock()) as discover:
            async with _agent_with_overrides_ctx(mcp_server_store=store) as agent:
                await agent._discover_mcp_tools()
                assert not any(isinstance(t, MCPTool) for t in agent._tools or [])
        discover.assert_not_awaited()

    async def test_config_servers_alone_are_not_used(self) -> None:
        config = OpenDataSciConfig(mcp_servers=[MCPServerSpec(name="a", url="http://a")])
        with patch("opendatasci.agents.agents.discover_mcp_tools", AsyncMock()) as discover:
            async with _agent_with_overrides_ctx(config=config):
                pass
        discover.assert_not_awaited()


# ---------------------------------------------------------------------------
# computer use
# ---------------------------------------------------------------------------


class TestComputerUse:
    async def test_what_its_tools_queue_reaches_the_model_after_their_step(
        self, tmp_path: Path
    ) -> None:
        from opendatasci.memory.messages import ToolOutputMessage
        from tests.unit.computer_use.test_base import FakeComputer

        computer = FakeComputer(tmp_path)
        create_tools = MagicMock(return_value=[])
        async with _agent_with_overrides_ctx(
            computer_use_manager=computer, create_tools=create_tools
        ) as agent:
            kwargs = create_tools.call_args.kwargs
            assert kwargs["computer_use_manager"] is computer
            screenshot = ToolOutputMessage(content=to_text_content_blocks("screenshot"))
            await kwargs["tool_outputs"].put(screenshot)
            update = await agent._synchronization_node.ainvoke(AgentState())
        assert update["messages"] == [screenshot]

    async def test_the_system_prompt_offers_computer_use_mode(self, tmp_path: Path) -> None:
        from tests.unit.computer_use.test_base import FakeComputer

        async with _agent_with_overrides_ctx(computer_use_manager=FakeComputer(tmp_path)) as agent:
            offered = agent._build_system_context(AgentState())
            active = agent._build_system_context(AgentState(is_computer_use_mode=True))
        assert 'switch_mode(mode="computer_use")' in str(offered[0].content)
        assert "Computer Use Mode" not in str(offered[0].content)
        assert "Computer Use Mode" in str(active[0].content)

    async def test_no_computer_use_without_a_computer(self) -> None:
        async with _make_agent_ctx() as agent:
            offered = agent._build_system_context(AgentState())
        assert "computer_use" not in str(offered[0].content)
