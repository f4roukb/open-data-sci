"""Resuming a desktop conversation in a later desktop session: a real agent,
its SQLite checkpoints on disk, and a scripted LLM."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from opendatasci.agents.agents import Agent, Invocation
from opendatasci.agents.desktop_sessions import (
    list_desktop_conversations,
    open_desktop_checkpointer,
)
from opendatasci.agents.interrupts import ApprovalRequest, ask_user
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.memory.messages import UserMessage
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.streaming import ApprovalRequiredEvent, InputRequiredEvent, ResponseEvent
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager
from opendatasci.tools.user_interaction import AskUserMcqTool
from opendatasci.workspace.desktop import DesktopWorkspace
from tests.component.conftest import _ScriptedChatModel, _StubSandboxFactory

_QUESTION = AIMessage(
    content="",
    tool_calls=[
        {
            "name": AskUserMcqTool.TOOL_NAME,
            "args": {
                "question": "Which target?",
                "choice_a": "sales",
                "choice_b": "profit",
                "choice_c": "units",
                "summary": "Asking the target",
                "communication": "I need one decision.",
            },
            "id": "call-1",
        }
    ],
)


@asynccontextmanager
async def _desktop_agent(
    workspace: Path,
    sandbox: object,
    replies: list[AIMessage],
    extra_tools: Sequence[BaseTool] = (),
    **kwargs: Any,
) -> AsyncIterator[Agent]:
    """An agent of session "s" saving its conversation as the desktop's does."""
    llm = _ScriptedChatModel(messages=iter(replies))
    with (
        patch("opendatasci.agents.agents.create_model", return_value=llm),
        patch("opendatasci.agents.agents.create_secondary_model", return_value=None),
        patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
    ):
        agent = Agent(
            workspace=DesktopWorkspace(workspace),
            session_id="s",
            tenant_id="me",
            context_store=DesktopContextStore(workspace),
            skill_store=DesktopSkillStore(),
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
            sandbox_factory=_StubSandboxFactory(sandbox),  # type: ignore[arg-type]
            checkpointer=open_desktop_checkpointer(workspace, "s"),
            tools=[AskUserMcqTool(), *extra_tools],
            durability="exit",
            **kwargs,
        )
        async with agent:
            yield agent


async def _events(stream: AsyncIterator[object]) -> list[object]:
    return [event async for event in stream]


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    workspace = tmp_path / "data"
    workspace.mkdir()
    return workspace


async def test_a_conversation_paused_on_a_question_is_carried_on_later(
    workspace: Path, mock_sandbox: object
) -> None:
    async with _desktop_agent(
        workspace, mock_sandbox, [AIMessage(content="one"), _QUESTION]
    ) as agent:
        await _events(agent.astream(Invocation.from_text("first?")))
        events = await _events(agent.astream(Invocation.from_text("second?")))
        assert isinstance(events[-1], InputRequiredEvent)

    [conversation] = await list_desktop_conversations(workspace)
    assert (conversation.session_id, conversation.first_message) == ("s", "first?")

    async with _desktop_agent(
        workspace, mock_sandbox, [AIMessage(content="profit it is")]
    ) as resumed:
        transcript = await resumed.get_transcript()
        assert [(t.user_message, t.agent_response) for t in transcript.turns] == [
            ("first?", "one"),
            ("second?", "I need one decision."),
        ]
        assert transcript.pending == InputRequiredEvent(
            content="Which target?", choices=["sales", "profit", "units"]
        )
        events = await _events(resumed.resume_with_input("profit"))
        assert isinstance(events[-1], ResponseEvent)
        assert events[-1].content == "profit it is"


async def test_a_compacted_conversation_is_listed_by_what_it_started_with(
    workspace: Path, mock_sandbox: object
) -> None:
    answers = [AIMessage(content="one"), AIMessage(content="summary"), AIMessage(content="two")]
    async with _desktop_agent(workspace, mock_sandbox, answers) as agent:
        await _events(agent.astream(Invocation.from_text("first?")))
        await agent.compact_chat_history()
        [conversation] = await list_desktop_conversations(workspace)
        assert conversation.first_message == "first?"
        await _events(agent.astream(Invocation.from_text("second?")))
    [conversation] = await list_desktop_conversations(workspace)
    assert conversation.first_message == "first?"


@pytest.mark.parametrize("restarted", [False, True])
async def test_a_turn_stopped_in_a_tool_is_remembered(
    workspace: Path, mock_sandbox: object, restarted: bool
) -> None:
    started = asyncio.Event()

    @tool
    async def train() -> str:
        """Train a model."""
        started.set()
        await asyncio.Event().wait()
        return "never"

    training = AIMessage(content="", tool_calls=[{"name": "train", "args": {}, "id": "call-1"}])
    after = [AIMessage(content="using 2026 only"), AIMessage(content="bye")]

    async def carry_on(agent: Agent) -> None:
        events = await _events(agent.astream(Invocation.from_text("only 2026")))
        assert isinstance(events[-1], ResponseEvent), events[-1]
        assert events[-1].content == "using 2026 only"
        state = await agent.graph.aget_state(agent._graph_config)
        request, call, result, correction, _answer = state.values["messages"]
        assert "predict churn" in str(request.content)
        assert call.tool_calls[0]["id"] == result.tool_call_id == "call-1"
        assert isinstance(result, ToolMessage) and "Interrupted" in str(result.content)
        assert "only 2026" in str(correction.content)

        await _events(agent.astream(Invocation.from_text("thanks")))
        assert (await agent.get_transcript()).turns[0].user_message == "predict churn\n\nonly 2026"

    async with _desktop_agent(workspace, mock_sandbox, [training, *after], [train]) as agent:
        turn = asyncio.create_task(_events(agent.astream(Invocation.from_text("predict churn"))))
        await started.wait()
        turn.cancel()
        await asyncio.wait({turn})
        if not restarted:
            await carry_on(agent)
    if restarted:
        async with _desktop_agent(workspace, mock_sandbox, after, [train]) as agent:
            await carry_on(agent)


@pytest.mark.parametrize("restarted", [False, True])
async def test_each_approval_of_a_step_reaches_its_own_tool(
    workspace: Path, mock_sandbox: object, restarted: bool
) -> None:
    ran: list[str] = []
    # The second tool asks before the first the second time around, as an
    # approval first has a model describe the command, which takes a while or not.
    delays = {"delete_a": iter([0.0, 0.05, 0.05]), "delete_b": iter([0.05, 0.0, 0.0])}

    def guarded(name: str) -> BaseTool:
        async def run(summary: str) -> str:
            """Delete something."""
            await asyncio.sleep(next(delays[name]))
            if not ask_user(ApprovalRequest(command=name, description=name)):
                return "declined"
            ran.append(name)
            return "deleted"

        return tool(name)(run)

    @tool
    async def install(summary: str) -> str:
        """Install something."""
        ran.append("install")
        return "installed"

    tools = [install, guarded("delete_a"), guarded("delete_b")]
    step = AIMessage(
        content="",
        tool_calls=[{"name": t.name, "args": {"summary": t.name}, "id": t.name} for t in tools],
    )

    async with AsyncExitStack() as stack:
        agent = await stack.enter_async_context(
            _desktop_agent(workspace, mock_sandbox, [step, AIMessage(content="done")], tools)
        )
        events = await _events(agent.astream(Invocation.from_text("clean up")))
        assert events[-1] == ApprovalRequiredEvent(command="delete_a", description="delete_a")

        events = await _events(agent.resume_with_approval(True))
        assert events[-1] == ApprovalRequiredEvent(command="delete_b", description="delete_b")
        assert ran == ["install", "delete_a"]

        if restarted:
            await stack.aclose()
            agent = await stack.enter_async_context(
                _desktop_agent(workspace, mock_sandbox, [AIMessage(content="done")], tools)
            )
        events = await _events(agent.resume_with_approval(False))
        assert events[-1] == ResponseEvent(content="done")
        assert ran == ["install", "delete_a"]


async def test_a_message_sent_while_the_agent_works_reaches_it_at_its_next_step(
    workspace: Path, mock_sandbox: object
) -> None:
    waiting: list[Invocation] = []

    @tool
    async def train() -> str:
        """Train a model."""
        waiting.append(Invocation.from_text("use recall"))
        return "trained"

    async def pull() -> list[Invocation]:
        pulled = list(waiting)
        waiting.clear()
        return pulled

    training = AIMessage(content="", tool_calls=[{"name": "train", "args": {}, "id": "call-1"}])
    replies = [training, AIMessage(content="recall it is")]
    async with _desktop_agent(
        workspace, mock_sandbox, replies, [train], pull_user_messages=pull
    ) as agent:
        events = await _events(agent.astream(Invocation.from_text("predict churn")))
        assert events[-1] == ResponseEvent(content="recall it is")
        state = await agent.graph.aget_state(agent._graph_config)
        _request, _call, result, correction, _answer = state.values["messages"]
        assert result.content == "trained"
        assert isinstance(correction, UserMessage)
        assert "use recall" in str(correction.content)
        [turn] = (await agent.get_transcript()).turns
        assert turn.user_message == "predict churn\n\nuse recall"
