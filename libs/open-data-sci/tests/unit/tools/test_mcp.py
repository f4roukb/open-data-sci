"""Unit tests for opendatasci.tools.mcp."""

import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp.types import TextContent, Tool

from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.tools.mcp import (
    MCPConnections,
    MCPTool,
    _server_tag,
    check_mcp_server,
    discover_mcp_tools,
)

_HTTP_SERVER = MCPServerSpec(name="server-a", url="http://localhost:8080")


def _fake_session(**overrides: Any) -> MagicMock:
    session = MagicMock()
    session.list_tools = AsyncMock(return_value=MagicMock(tools=[]))
    session.call_tool = AsyncMock()
    session.initialize = AsyncMock()
    for key, value in overrides.items():
        setattr(session, key, value)
    return session


def _patched_session(session: MagicMock):
    @asynccontextmanager
    async def _cm(server: MCPServerSpec, *, timeout: float = 0.0) -> AsyncIterator[MagicMock]:
        yield session

    return patch("opendatasci.tools.mcp._mcp_session", _cm)


# ---------------------------------------------------------------------------
# check_mcp_server
# ---------------------------------------------------------------------------


class TestCheckMcpServer:
    async def test_raises_when_unreachable(self) -> None:
        @asynccontextmanager
        async def _boom(server: MCPServerSpec, *, timeout: float = 0.0) -> AsyncIterator[Any]:
            raise ConnectionError("refused")
            yield  # pragma: no cover

        with patch("opendatasci.tools.mcp._mcp_session", _boom):
            with pytest.raises(ConnectionError):
                await check_mcp_server(_HTTP_SERVER)

    async def test_lists_tools_on_success(self) -> None:
        session = _fake_session()
        with _patched_session(session):
            await check_mcp_server(_HTTP_SERVER)
        session.list_tools.assert_awaited_once()


# ---------------------------------------------------------------------------
# discover_mcp_tools
# ---------------------------------------------------------------------------


class TestDiscoverMcpTools:
    async def test_returns_empty_list_for_no_servers(self) -> None:
        assert await discover_mcp_tools([], MCPConnections()) == []

    async def test_skips_unreachable_server_with_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        @asynccontextmanager
        async def _boom(server: MCPServerSpec, *, timeout: float = 0.0) -> AsyncIterator[Any]:
            raise ConnectionError("refused")
            yield  # pragma: no cover

        with patch("opendatasci.tools.mcp._mcp_session", _boom):
            result = await discover_mcp_tools([_HTTP_SERVER], MCPConnections())
        assert result == []
        assert "Failed to connect to MCP server 'server-a'" in caplog.text

    async def test_the_warning_says_what_went_wrong_inside_an_exception_group(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        @asynccontextmanager
        async def _boom(server: MCPServerSpec, *, timeout: float = 0.0) -> AsyncIterator[Any]:
            raise ExceptionGroup("tasks", [ExceptionGroup("t", [ConnectionError("refused")])])
            yield  # pragma: no cover

        with patch("opendatasci.tools.mcp._mcp_session", _boom):
            await discover_mcp_tools([_HTTP_SERVER], MCPConnections())
        assert "ConnectionError: refused" in caplog.text
        assert "ExceptionGroup" not in caplog.text

    async def test_wraps_tools_from_reachable_server(self) -> None:
        tool_def = MagicMock(
            description="does a thing",
            input_schema={
                "type": "object",
                "properties": {"arg": {"type": "string"}},
                "required": ["arg"],
            },
        )
        tool_def.name = "my_tool"
        session = _fake_session(list_tools=AsyncMock(return_value=MagicMock(tools=[tool_def])))
        with _patched_session(session):
            result = await discover_mcp_tools([_HTTP_SERVER], MCPConnections())
        assert len(result) == 1
        assert isinstance(result[0], MCPTool)
        assert result[0].name == f"mcp{_server_tag(_HTTP_SERVER)}__my_tool"
        assert result[0].mcp_tool_name == "my_tool"

    async def test_namespaces_tools_by_server_to_avoid_collisions(self) -> None:
        def _tool_def(name: str) -> MagicMock:
            td = MagicMock(description="", input_schema={})
            td.name = name
            return td

        server_a = MCPServerSpec(name="a", url="http://a")
        server_b = MCPServerSpec(name="b", url="http://b")

        sessions = {
            "http://a": _fake_session(
                list_tools=AsyncMock(return_value=MagicMock(tools=[_tool_def("shared_tool")]))
            ),
            "http://b": _fake_session(
                list_tools=AsyncMock(return_value=MagicMock(tools=[_tool_def("shared_tool")]))
            ),
        }

        @asynccontextmanager
        async def _cm(server: MCPServerSpec, *, timeout: float = 0.0) -> AsyncIterator[MagicMock]:
            yield sessions[server.url]

        with patch("opendatasci.tools.mcp._mcp_session", _cm):
            result = await discover_mcp_tools([server_a, server_b], MCPConnections())
        names = {t.name for t in result}
        assert names == {
            f"mcp{_server_tag(server_a)}__shared_tool",
            f"mcp{_server_tag(server_b)}__shared_tool",
        }
        assert len(names) == 2  # different servers must get different tags

    async def test_skips_malformed_tool_definition_with_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        bad_def = MagicMock(description="", input_schema="not-a-dict")
        bad_def.name = "bad_tool"
        session = _fake_session(list_tools=AsyncMock(return_value=MagicMock(tools=[bad_def])))
        with _patched_session(session):
            result = await discover_mcp_tools([_HTTP_SERVER], MCPConnections())
        assert result == []
        assert "Failed to wrap MCP tool 'bad_tool'" in caplog.text


class TestServerSchema:
    """The model sees the schema the server publishes, and the server what the model sent."""

    SCHEMA: dict[str, Any] = {
        "type": "object",
        "properties": {
            "orderBy": {"type": "string", "enum": ["asc", "desc"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "filter": {
                "type": "object",
                "properties": {"minPrice": {"type": "number"}},
                "required": ["minPrice"],
            },
        },
        "required": ["filter"],
    }

    async def _discover(self, session: MagicMock, schema: dict[str, Any]) -> BaseTool:
        definition = Tool(name="search", description="Searches.", input_schema=schema)
        session.list_tools.return_value = MagicMock(tools=[definition])
        with _patched_session(session):
            [tool] = await discover_mcp_tools([_HTTP_SERVER], MCPConnections())
        return tool

    async def test_the_model_sees_the_whole_schema(self) -> None:
        tool = await self._discover(_fake_session(), self.SCHEMA)
        function = convert_to_openai_tool(tool)["function"]
        assert function["description"] == "Searches."
        assert function["parameters"] == self.SCHEMA

    async def test_a_tool_without_arguments(self) -> None:
        tool = await self._discover(_fake_session(), {"type": "object"})
        assert convert_to_openai_tool(tool)["function"]["parameters"]["properties"] == {}

    async def test_the_arguments_reach_the_server_as_sent(self) -> None:
        session = _fake_session()
        session.call_tool.return_value = MagicMock(
            content=[TextContent(type="text", text="found")], is_error=False
        )
        tool = await self._discover(session, self.SCHEMA)
        arguments = {"orderBy": "asc", "filter": {"minPrice": 3}}
        with _patched_session(session):
            assert await tool.ainvoke(arguments) == "found"
        session.call_tool.assert_awaited_once_with("search", arguments, read_timeout_seconds=None)


# ---------------------------------------------------------------------------
# MCPTool._arun
# ---------------------------------------------------------------------------


_CALL = {"name": "echo", "args": {}, "id": "1", "type": "tool_call"}


class TestMCPToolArun:
    def _tool(self) -> MCPTool:
        return MCPTool(
            name=f"mcp{_server_tag(_HTTP_SERVER)}__echo",
            description="echoes",
            args_schema={"type": "object", "properties": {}},
            server=_HTTP_SERVER,
            mcp_tool_name="echo",
            connections=MCPConnections(),
        )

    async def test_formats_text_response(self) -> None:
        content = [TextContent(type="text", text="hello from mcp")]
        result_obj = MagicMock(content=content, is_error=False, structured_content=None)
        session = _fake_session(call_tool=AsyncMock(return_value=result_obj))
        with _patched_session(session):
            result = await self._tool()._arun(msg="hi")
        assert result == "hello from mcp"

    async def test_falls_back_to_structured_content_when_no_text_parts(self) -> None:
        result_obj = MagicMock(content=[], is_error=False, structured_content={"a": 1})
        session = _fake_session(call_tool=AsyncMock(return_value=result_obj))
        with _patched_session(session):
            result = await self._tool()._arun()
        assert json.loads(result) == {"a": 1}

    async def test_reports_mcp_error(self) -> None:
        content = [TextContent(type="text", text="bad args")]
        result_obj = MagicMock(content=content, is_error=True, structured_content=None)
        session = _fake_session(call_tool=AsyncMock(return_value=result_obj))
        with _patched_session(session):
            result = await self._tool().ainvoke(_CALL)
        assert result.status == "error"
        assert result.content == "MCP error from 'echo': bad args"

    async def test_connection_failure_returns_error_message(self) -> None:
        @asynccontextmanager
        async def _boom(server: MCPServerSpec, *, timeout: float = 0.0) -> AsyncIterator[Any]:
            raise ConnectionError("refused")
            yield  # pragma: no cover

        with patch("opendatasci.tools.mcp._mcp_session", _boom):
            result = await self._tool().ainvoke(_CALL)
        assert result.status == "error"
        assert "Error calling MCP tool" in result.content
