"""Unit tests for opendatasci.agents.workers.

Most WorkerAgent tests live in test_agents.py; these cover what this module
adds on its own: skill files in the system context and messages from other
agents reaching the worker between steps.
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from opendatasci.agents.states import AgentState
from opendatasci.agents.workers import WorkerAgent
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
from opendatasci.memory.messages import AgentToAgentMessage
from opendatasci.skills.base import Skill, SkillFile


class _NoArgs(BaseModel):
    pass


def _tool(name: str) -> StructuredTool:
    async def _arun() -> str:
        return "ok"

    return StructuredTool(name=name, description="t", args_schema=_NoArgs, coroutine=_arun)


def test_system_context_has_active_skills_then_their_files() -> None:
    worker = WorkerAgent(tools=[], llm=MagicMock())
    worker._current_system_prompt = "base"
    state = AgentState(
        active_skills=[Skill(name="s", content="skill body")],
        active_skill_files=[SkillFile(skill="s", path="references/x.md", content="file body")],
    )
    contents = [str(m.content) for m in worker._build_system_context(state)]
    assert len(contents) == 3
    assert "base" in contents[0]
    assert "skill body" in contents[1]
    assert "file body" in contents[2]


async def test_receives_messages_from_other_agents_between_steps(tmp_path: Path) -> None:
    calls: list[list[Any]] = []
    async with DesktopCrossSessionCommunicationManager(tmp_path).for_agent("main") as main:

        async def _respond(messages: list[Any], *_: object, **__: object) -> AIMessage:
            calls.append(list(messages))
            if len(calls) == 1:
                await main.send("use file B", agent_id="w1")
                return AIMessage(content="", tool_calls=[{"name": "noop", "args": {}, "id": "1"}])
            return AIMessage(content="done")

        llm = MagicMock()
        llm.bind_tools.return_value.ainvoke = _respond
        worker = WorkerAgent(
            tools=[_tool("noop")], llm=llm, agent_id="w1", cross_session_manager=main
        )
        assert await worker.ainvoke("task", "prompt") == "done"

    second_call = calls[1]
    tool_result_index = next(i for i, m in enumerate(second_call) if isinstance(m, ToolMessage))
    received = second_call[tool_result_index + 1 :]
    assert any(
        isinstance(m, AgentToAgentMessage) and "use file B" in str(m.content) for m in received
    )
