"""Resuming a desktop conversation in a later desktop session: a real agent,
its SQLite checkpoints on disk, and a scripted LLM."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from opendatasci.agents.agents import Agent, Invocation
from opendatasci.agents.desktop_sessions import (
    list_desktop_conversations,
    open_desktop_checkpointer,
)
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.streaming import InputRequiredEvent, ResponseEvent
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
            },
            "id": "call-1",
        }
    ],
)


@asynccontextmanager
async def _desktop_agent(
    workspace: Path, sandbox: object, replies: list[AIMessage]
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
            tools=[AskUserMcqTool()],
            durability="exit",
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
            ("second?", ""),
        ]
        assert transcript.pending == InputRequiredEvent(
            content="Which target?", choices=["sales", "profit", "units"]
        )
        events = await _events(resumed.resume_with_input("profit"))
        assert isinstance(events[-1], ResponseEvent)
        assert events[-1].content == "profit it is"
