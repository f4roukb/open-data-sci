"""MCP (Model Context Protocol) integration: connect to MCP servers, discover
their tools, and wrap each as an :class:`~opendatasci.tools.base.OpenDataSciBaseTool`.

A remote server is reached over ``"http"`` (Streamable HTTP) or ``"sse"`` (the
older Server-Sent Events transport some servers still use), a local one by
running its command (``"stdio"``). A local server runs as the user, outside the
sandbox, so only the user may configure one (see
:func:`~opendatasci.integrations.base.parse_mcp_servers` and ``DesktopConfig``).
"""

import asyncio
import hashlib
import json
import logging
import re
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Self, override

import httpx2
from langchain_core.tools import BaseTool, ToolException
from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import CONNECTION_CLOSED, TextContent
from mcp.types import Tool as MCPToolDef

from opendatasci.entities.mcp import MCPServerSpec, MCPTransport
from opendatasci.tools.base import OpenDataSciBaseTool

# Timeout for an actual tool call — these can legitimately take a while.
_MCP_CALL_TIMEOUT = 30.0
# Tighter timeout for connectivity checks and tool-discovery passes, which
# run on the manual-add path and at the start of every agent turn and must
# not let one slow/unreachable server stall the whole session.
_MCP_DISCOVERY_TIMEOUT = 8.0
# For a local server to start: npx or uvx may have to download it first.
_STDIO_START_TIMEOUT = 120.0
# For a local server's tool to answer: unlike a remote one, it shows no sign of life.
_STDIO_CALL_TIMEOUT = 300.0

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
    connection = f"{server.transport.value}:{server.identity}"
    digest = hashlib.sha256(connection.encode("utf-8")).hexdigest()
    return digest[:5]


@asynccontextmanager
async def _mcp_session(
    server: MCPServerSpec, *, timeout: float = _MCP_CALL_TIMEOUT
) -> AsyncIterator[ClientSession]:
    """Open a connection to *server*, complete the MCP handshake, and yield a ready session."""
    headers = server.headers or None
    if server.transport is MCPTransport.STDIO:
        async with _stdio_session(server) as session:
            yield session
    elif server.transport is MCPTransport.SSE:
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


@asynccontextmanager
async def _stdio_session(server: MCPServerSpec) -> AsyncIterator[ClientSession]:
    """Run *server*'s command and yield a session with it, until the context ends."""
    parameters = StdioServerParameters(
        command=server.command,
        args=server.args,
        # Added to a few variables such as PATH and HOME: not the user's API keys.
        env=server.env,
        # Not the current folder, often the workspace: npx or python would run
        # code from it, which the agent could have written.
        cwd=Path.home(),
    )
    # Its messages would otherwise be printed over the terminal app.
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as log:
        started = False
        try:
            async with (
                stdio_client(parameters, errlog=log) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                async with asyncio.timeout(_STDIO_START_TIMEOUT):
                    await session.initialize()
                started = True
                yield session
        except Exception as exc:
            if started:
                raise
            log.seek(0)
            printed = log.read().strip().splitlines()
            reason = f"{_describe(exc)} ({printed[-1]})" if printed else _describe(exc)
            raise ConnectionError(f"{server.command!r} didn't start: {reason}") from exc


class _LocalServer:
    """A stdio server kept running, and the session with it.

    A task of its own holds them: they must be closed by the task that opened
    them, while any may use them.
    """

    def __init__(self, server: MCPServerSpec) -> None:
        self._server = server
        self._session: asyncio.Future[ClientSession] = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            async with _mcp_session(self._server) as session:
                self._session.set_result(session)
                await self._stop.wait()
        except Exception as exc:
            if self._session.done():
                logger.debug("MCP server %r ended: %s", self._server.name, _describe(exc))
            else:
                self._session.set_exception(exc)
                self._session.exception()  # seen, though no one may be waiting for it

    async def session(self, timeout: float) -> ClientSession:
        """The session, once the server has started: waits for up to *timeout*."""
        try:
            return await asyncio.wait_for(asyncio.shield(self._session), timeout)
        except TimeoutError:
            raise TimeoutError("it is still starting; its tools are added once it has") from None

    async def is_running(self) -> bool:
        """Whether the server is starting or answers. One too busy to answer is running."""
        if self._task.done():
            return False
        if not self._session.done():
            return True
        try:
            await asyncio.wait_for(self._session.result().send_ping(), _MCP_DISCOVERY_TIMEOUT)
        except MCPError as exc:
            return exc.code != CONNECTION_CLOSED
        except TimeoutError:
            pass
        return True

    async def stop(self) -> None:
        if self._session.done():
            self._stop.set()
        else:
            self._task.cancel()
        await asyncio.wait([self._task])


class MCPConnections:
    """An agent's connections to MCP servers.

    Each request to a remote server has a connection of its own. A local server
    is started once and kept running until the agent closes: starting it can take
    seconds, and it may hold state from one call to the next, such as a browser.
    """

    def __init__(self) -> None:
        self._local: dict[str, _LocalServer] = {}
        # The servers the last discovery got no tools from: name to why.
        self.unreachable: dict[str, str] = {}

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.keep_only([])

    @asynccontextmanager
    async def session(
        self, server: MCPServerSpec, *, timeout: float = _MCP_CALL_TIMEOUT
    ) -> AsyncIterator[ClientSession]:
        """A ready session with *server*, started (again) if it is local and isn't running."""
        if server.transport is not MCPTransport.STDIO:
            async with _mcp_session(server, timeout=timeout) as session:
                yield session
            return
        key = server.identity
        local = self._local.get(key)
        if local is not None and not await local.is_running():
            await local.stop()
            if self._local.get(key) is local:
                del self._local[key]
        local = self._local.get(key)  # another call may have started it again meanwhile
        if local is None:
            local = self._local[key] = _LocalServer(server)
        yield await local.session(timeout)

    async def keep_only(self, servers: list[MCPServerSpec]) -> None:
        """Stop the local servers that aren't among *servers*."""
        kept = {server.identity for server in servers}
        stopped = [self._local.pop(key) for key in set(self._local) - kept]
        await asyncio.gather(*(local.stop() for local in stopped))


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
    connections: MCPConnections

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
            async with self.connections.session(self.server) as session:
                result = await session.call_tool(
                    self.mcp_tool_name,
                    kwargs,
                    read_timeout_seconds=(
                        _STDIO_CALL_TIMEOUT
                        if self.server.transport is MCPTransport.STDIO
                        else None  # the connection's
                    ),
                )
        except Exception as exc:
            raise ToolException(
                f"Error calling MCP tool '{self.mcp_tool_name}' on "
                f"'{self.server.name}': {_describe(exc)}"
            ) from exc

        parts = [block.text for block in result.content if isinstance(block, TextContent)]
        if parts:
            text = "\n".join(parts)
        elif result.structured_content is not None:
            text = json.dumps(result.structured_content)
        else:
            text = json.dumps([block.model_dump(mode="json") for block in result.content])

        if result.is_error:
            raise ToolException(f"MCP error from '{self.mcp_tool_name}': {text or 'unknown error'}")
        return text or "(no output)"


async def _discover_server_tools(
    server: MCPServerSpec, connections: MCPConnections
) -> list[BaseTool]:
    """Fetch *server*'s tool manifest and wrap each entry as an :class:`MCPTool`.

    Returns an empty list (with a logged warning) if the server can't be
    reached or doesn't respond in time — one bad server never blocks the
    others' tools from loading.
    """
    try:
        async with connections.session(server, timeout=_MCP_DISCOVERY_TIMEOUT) as session:
            result = await asyncio.wait_for(session.list_tools(), _MCP_DISCOVERY_TIMEOUT)
    except Exception as exc:
        # Not a command's arguments, which may hold credentials.
        where = server.url or server.command
        logger.warning(
            "Failed to connect to MCP server %r (%s): %s", server.name, where, _describe(exc)
        )
        connections.unreachable[server.name] = _describe(exc)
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
                    connections=connections,
                )
            )
        except Exception as exc:
            logger.warning(
                "Failed to wrap MCP tool %r from %r: %s", tool_def.name, server.name, exc
            )
    return tools


async def discover_mcp_tools(
    servers: list[MCPServerSpec], connections: MCPConnections
) -> list[BaseTool]:
    """Connect to each of *servers* concurrently and return every tool they expose.

    The local servers of *connections* that are no longer among them are stopped,
    and its ``unreachable`` says which servers couldn't be reached.

    Meant to be called regularly (once per agent turn), not just at startup —
    a server can enable or disable tools between calls, and this is how the
    agent picks that up. Each server gets a bounded discovery timeout so one
    unreachable server can't stall the rest.
    """
    await connections.keep_only(servers)
    connections.unreachable = {}
    results = await asyncio.gather(*(_discover_server_tools(s, connections) for s in servers))
    return [tool for server_tools in results for tool in server_tools]
