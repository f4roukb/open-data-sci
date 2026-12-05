"""Unit tests for opendatasci.tools.messaging (list_agents / message_agent)."""

from pathlib import Path

from langchain_core.tools import BaseTool

from opendatasci.communication import LocalCrossSessionCommunicationManager
from opendatasci.tools.messaging import create_messaging_tools


def _tools(manager: LocalCrossSessionCommunicationManager) -> dict[str, BaseTool]:
    return {tool.name: tool for tool in create_messaging_tools(manager)}


async def _call(tool: BaseTool, **args: object) -> str:
    return await tool.ainvoke({"summary": "s", "communication": "c", **args})


def _manager(tmp_path: Path, agent_id: str) -> LocalCrossSessionCommunicationManager:
    return LocalCrossSessionCommunicationManager(workspace_path=tmp_path, agent_id=agent_id)


def test_tool_names(tmp_path: Path) -> None:
    assert list(_tools(_manager(tmp_path, "a"))) == ["list_agents", "message_agent"]


class TestListAgents:
    async def test_lists_other_agents_and_own_id(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b"):
            result = await _call(_tools(a)["list_agents"])
        assert "b" in result
        assert "Your agent ID is a" in result

    async def test_no_other_agents(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            assert "No other agents" in await _call(_tools(a)["list_agents"])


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
