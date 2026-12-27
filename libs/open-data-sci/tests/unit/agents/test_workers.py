"""Unit tests for opendatasci.agents.workers.

Most WorkerAgent tests live in test_agents.py; these cover what this module
adds on its own: loaded skills in the conversation and messages from other
agents reaching the worker between steps.
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from opendatasci.agents.workers import WorkerAgent
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
from opendatasci.entities.providers import Provider
from opendatasci.memory.messages import AgentToAgentMessage, SkillMessage
from opendatasci.skills.base import Skill
from opendatasci.tools.base import ToolOutputQueue


class _NoArgs(BaseModel):
    pass


def _tool(name: str) -> StructuredTool:
    async def _arun() -> str:
        return "ok"

    return StructuredTool(name=name, description="t", args_schema=_NoArgs, coroutine=_arun)


def _recording_llm(*replies: AIMessage) -> tuple[MagicMock, list[list[Any]]]:
    calls: list[list[Any]] = []
    queue = list(replies)

    async def _respond(messages: list[Any], *_: object, **__: object) -> AIMessage:
        calls.append(list(messages))
        return queue.pop(0)

    llm = MagicMock()
    llm.bind_tools.return_value.ainvoke = _respond
    return llm, calls


async def test_starts_with_its_skill_after_the_task() -> None:
    llm, calls = _recording_llm(AIMessage(content="done"))
    worker = WorkerAgent(tools=[], llm=llm, provider=Provider.ANTHROPIC)
    skill = Skill(name="s", content="skill body")
    assert await worker.ainvoke("task", "prompt", initial_active_skills=[skill]) == "done"

    [system, task, loaded] = calls[0]
    assert isinstance(system, SystemMessage)
    assert "skill body" not in str(system.content)
    assert "task" in str(task.content)
    assert isinstance(loaded, SkillMessage)
    assert "skill body" in str(loaded.content)


async def test_a_skill_it_loads_follows_the_step_and_keeps_the_system_prompt() -> None:
    outputs = ToolOutputQueue()

    async def _load() -> str:
        await outputs.put(SkillMessage.of(Skill(name="s", content="skill body")))
        return "loaded"

    load = StructuredTool(name="load", description="t", args_schema=_NoArgs, coroutine=_load)
    llm, calls = _recording_llm(
        AIMessage(content="", tool_calls=[{"name": "load", "args": {}, "id": "1"}]),
        AIMessage(content="done"),
    )
    worker = WorkerAgent(tools=[load], llm=llm, provider=Provider.ANTHROPIC, tool_outputs=outputs)
    assert await worker.ainvoke("task", "prompt") == "done"

    assert calls[1][0] == calls[0][0]
    assert isinstance(calls[1][-2], ToolMessage)
    assert isinstance(calls[1][-1], SkillMessage)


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
            tools=[_tool("noop")],
            llm=llm,
            provider=Provider.ANTHROPIC,
            agent_id="w1",
            cross_session_manager=main,
        )
        assert await worker.ainvoke("task", "prompt") == "done"

    second_call = calls[1]
    tool_result_index = next(i for i, m in enumerate(second_call) if isinstance(m, ToolMessage))
    received = second_call[tool_result_index + 1 :]
    assert any(
        isinstance(m, AgentToAgentMessage) and "use file B" in str(m.content) for m in received
    )


def test_has_no_disabled_tools(tmp_path: Path) -> None:
    """Turning a tool off turns it off for workers too, their messaging included."""
    llm = MagicMock()
    WorkerAgent(
        tools=[_tool("execute"), _tool("web_search")],
        llm=llm,
        provider=Provider.ANTHROPIC,
        disabled_tools=["web_search", "message_agent"],
        cross_session_manager=DesktopCrossSessionCommunicationManager(tmp_path).for_agent("main"),
    )
    [bound] = llm.bind_tools.call_args.args
    assert [tool.name for tool in bound] == ["execute", "list_agents"]
