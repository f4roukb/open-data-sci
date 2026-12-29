"""MCP (Model Context Protocol) integration: connect to HTTP/SSE MCP servers,
discover their tools, and wrap each as an :class:`~opendatasci.tools.base.OpenDataSciBaseTool`.

Only the two remote transports are supported — ``"http"`` (Streamable HTTP)
and ``"sse"`` (the older Server-Sent Events transport some servers still use).
stdio servers (``command``/``args``/``env``) are out of scope: this process
never launches a child process to talk to an MCP server, only HTTP(S) calls.
"""

import asyncio
import hashlib
import json
import logging
import re
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, override

import httpx2
from langchain_core.tools import BaseTool
from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import TextContent
from mcp.types import Tool as MCPToolDef

from opendatasci.entities.mcp import MCPServerSpec, MCPTransport
from opendatasci.tools.base import OpenDataSciBaseTool

# Timeout for an actual tool call — these can legitimately take a while.
_MCP_CALL_TIMEOUT = 30.0
# Tighter timeout for connectivity checks and tool-discovery passes, which
# run on the manual-add path and at the start of every agent turn and must
# not let one slow/unreachable server stall the whole session.
_MCP_DISCOVERY_TIMEOUT = 8.0

logger = logging.getLogger(__name__)


def _sanitize_tool_name_part(value: str) -> str:
    """Keep only the characters LLM providers accept in a tool name."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", value) or "server"


def _server_tag(server: MCPServerSpec) -> str:
    """A short, deterministic, collision-resistant tag identifying *server*.

    Server *names* are free text (can collide, differ only by case, contain
    characters no LLM provider accepts in a tool name, ...), so tool names
    are namespaced by a hash of the server's connection identity instead.
    ``hashlib.sha256`` rather than the builtin ``hash()``: ``hash()`` on a
    ``str`` is randomly salted per process (``PYTHONHASHSEED``), so the same
    server would get a different tag every run — sha256 is stable across
    runs and processes, which matters since this tag is what the model
    learns to call the tool by.
    """
    digest = hashlib.sha256(f"{server.transport.value}:{server.url}".encode("utf-8")).hexdigest()
    return digest[:5]


@asynccontextmanager
async def _mcp_session(
    server: MCPServerSpec, *, timeout: float = _MCP_CALL_TIMEOUT
) -> AsyncIterator[ClientSession]:
    """Open a connection to *server*, complete the MCP handshake, and yield a ready session."""
    headers = server.headers or None
    if server.transport is MCPTransport.SSE:
        transport_cm = sse_client(server.url, headers=headers, timeout=timeout)
        async with transport_cm as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session
    else:
        # streamable_http_client no longer takes headers/timeout directly;
        # configure them on the httpx client we hand it instead.
        http_client = create_mcp_http_client(headers=headers, timeout=httpx2.Timeout(timeout))
        async with http_client:
            async with streamable_http_client(server.url, http_client=http_client) as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    yield session


def _describe(exc: BaseException) -> str:
    """What went wrong: the transports wrap it in exception groups."""
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


async def check_mcp_server(server: MCPServerSpec) -> None:
    """Verify *server* is reachable and speaks MCP, raising on failure."""
    async with _mcp_session(server, timeout=_MCP_DISCOVERY_TIMEOUT) as session:
        await session.list_tools()


class MCPTool(OpenDataSciBaseTool):
    """A single tool exposed by a connected MCP server, discovered dynamically.

    One instance is created per (server, tool) pair on every discovery pass
    (see :func:`discover_mcp_tools`). *name* is namespaced with a short hash
    of the server's connection identity (see :func:`_server_tag`) so two
    servers exposing a same-named tool never collide — server *names* are
    free text and can't be trusted for that. The original, unqualified name
    is kept in *mcp_tool_name* for the actual ``tools/call`` request.
    """

    server: MCPServerSpec
    mcp_tool_name: str

    @override
    def _parse_input(
        self, tool_input: str | dict[str, Any], tool_call_id: str | None
    ) -> str | dict[str, Any]:
        """The arguments as the model gave them: the server names them, in camelCase
        or not, and checks them against its schema."""
        return tool_input

    @override
    async def _arun(self, **kwargs: Any) -> str:
        try:
            async with _mcp_session(self.server) as session:
                result = await session.call_tool(self.mcp_tool_name, kwargs)
        except Exception as exc:
            return (
                f"Error calling MCP tool '{self.mcp_tool_name}' on "
                f"'{self.server.name}': {_describe(exc)}"
            )

        parts = [block.text for block in result.content if isinstance(block, TextContent)]
        if parts:
            text = "\n".join(parts)
        elif result.structured_content is not None:
            text = json.dumps(result.structured_content)
        else:
            text = json.dumps([block.model_dump(mode="json") for block in result.content])

        if result.is_error:
            return f"MCP error from '{self.mcp_tool_name}': {text or 'unknown error'}"
        return text or "(no output)"


async def _discover_server_tools(server: MCPServerSpec) -> list[BaseTool]:
    """Fetch *server*'s tool manifest and wrap each entry as an :class:`MCPTool`.

    Returns an empty list (with a logged warning) if the server can't be
    reached or doesn't respond in time — one bad server never blocks the
    others' tools from loading.
    """
    try:
        async with _mcp_session(server, timeout=_MCP_DISCOVERY_TIMEOUT) as session:
            result = await session.list_tools()
    except Exception as exc:
        logger.warning(
            "Failed to connect to MCP server %r (%s): %s", server.name, server.url, _describe(exc)
        )
        return []

    server_tag = _server_tag(server)
    tools: list[BaseTool] = []
    tool_def: MCPToolDef
    for tool_def in result.tools:
        try:
            tools.append(
                MCPTool(
                    name=f"mcp{server_tag}__{_sanitize_tool_name_part(tool_def.name)}",
                    description=tool_def.description or "",
                    # The server's own schema. LangChain needs "properties", which a
                    # tool without arguments may leave out.
                    args_schema={"type": "object", "properties": {}, **tool_def.input_schema},
                    server=server,
                    mcp_tool_name=tool_def.name,
                )
            )
        except Exception as exc:
            logger.warning(
                "Failed to wrap MCP tool %r from %r: %s", tool_def.name, server.name, exc
            )
    return tools


async def discover_mcp_tools(servers: list[MCPServerSpec]) -> list[BaseTool]:
    """Connect to each of *servers* concurrently and return every tool they expose.

    Meant to be called regularly (once per agent turn), not just at startup —
    a server can enable or disable tools between calls, and this is how the
    agent picks that up. Each server gets a bounded discovery timeout so one
    unreachable server can't stall the rest.
    """
    if not servers:
        return []
    results = await asyncio.gather(*(_discover_server_tools(s) for s in servers))
    return [tool for server_tools in results for tool in server_tools]
