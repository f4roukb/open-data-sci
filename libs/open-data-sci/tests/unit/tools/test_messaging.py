"""Unit tests for opendatasci.tools.messaging (list_agents / message_agent)."""

import json
from datetime import datetime
from pathlib import Path

from langchain_core.tools import BaseTool

from opendatasci.communication import AgentType
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
from opendatasci.tools.messaging import create_messaging_tools


def _tools(manager: DesktopCrossSessionCommunicationManager) -> dict[str, BaseTool]:
    return {tool.name: tool for tool in create_messaging_tools(manager)}


async def _call(tool: BaseTool, **args: object) -> str:
    return await tool.ainvoke({"summary": "s", "communication": "c", **args})


def _manager(tmp_path: Path, agent_id: str) -> DesktopCrossSessionCommunicationManager:
    return DesktopCrossSessionCommunicationManager(tmp_path).for_agent(agent_id)


def test_tool_names(tmp_path: Path) -> None:
    assert list(_tools(_manager(tmp_path, "a"))) == ["list_agents", "message_agent"]


class TestListAgents:
    async def test_returns_json_with_other_agents_and_own_id(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b"):
            result = json.loads(await _call(_tools(a)["list_agents"]))
        assert result["your_agent_id"] == "a"
        (agent,) = result["agents"]
        assert (agent["agent_id"], agent["agent_type"]) == ("b", "agent")
        assert datetime.fromisoformat(agent["started_at"])

    async def test_workers_are_typed_as_workers(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, a.for_agent("w1", AgentType.WORKER):
            result = json.loads(await _call(_tools(a)["list_agents"]))
        assert [(x["agent_id"], x["agent_type"]) for x in result["agents"]] == [("w1", "worker")]

    async def test_no_other_agents(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            result = json.loads(await _call(_tools(a)["list_agents"]))
        assert result == {"your_agent_id": "a", "agents": []}


class TestMessageAgent:
    async def test_direct_message(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b") as b:
            result = await _call(_tools(a)["message_agent"], message="hi", agent_id="b")
            assert "b" in result
            assert [m.content for m in await b.receive()] == ["hi"]

    async def test_broadcast_when_agent_id_is_omitted(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b") as b:
            await _call(_tools(a)["message_agent"], message="all")
            assert [m.content for m in await b.receive()] == ["all"]

    async def test_broadcast_with_nobody_else(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            assert "No other agents" in await _call(_tools(a)["message_agent"], message="x")

    async def test_cannot_message_itself(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            result = await _call(_tools(a)["message_agent"], message="x", agent_id="a")
        assert "yourself" in result

    async def test_unknown_agent_points_to_list_agents(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            result = await _call(_tools(a)["message_agent"], message="x", agent_id="zz")
        assert "list_agents" in result
