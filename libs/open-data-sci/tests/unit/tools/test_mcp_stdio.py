"""Local MCP servers, run by a command: against a real one."""

import asyncio
import os
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from opendatasci.entities.mcp import MCPServerSpec, MCPTransport
from opendatasci.tools import mcp as mcp_module
from opendatasci.tools.mcp import MCPConnections, MCPTool, check_mcp_server, discover_mcp_tools

_SERVER = """
import os, sys, time
from mcp.server.mcpserver import MCPServer

time.sleep(float(os.environ.get("DELAY", "0")))
print("a message for the terminal", file=sys.stderr, flush=True)
server = MCPServer("local")
calls = 0

@server.tool()
def count() -> str:
    global calls
    calls += 1
    return f"{calls} {os.getpid()}"

@server.tool()
def variable(name: str) -> str:
    return os.environ.get(name, "(unset)")

@server.tool()
def folder() -> str:
    return os.getcwd()

@server.tool()
def stop() -> str:
    os._exit(3)

server.run(transport="stdio")
"""


@pytest.fixture
def server(tmp_path: Path) -> MCPServerSpec:
    script = tmp_path / "server.py"
    script.write_text(_SERVER)
    return MCPServerSpec(
        name="local", transport=MCPTransport.STDIO, command=sys.executable, args=[str(script)]
    )


@pytest.fixture
async def connections() -> AsyncIterator[MCPConnections]:
    async with MCPConnections() as opened:
        yield opened


async def _tools(server: MCPServerSpec, connections: MCPConnections) -> dict[str, MCPTool]:
    tools = await discover_mcp_tools([server], connections)
    return {tool.mcp_tool_name: tool for tool in tools if isinstance(tool, MCPTool)}


async def _pid(tools: dict[str, MCPTool]) -> int:
    return int((await tools["count"].ainvoke({})).split()[1])


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_one_process_serves_every_call_and_turn(
    server: MCPServerSpec, connections: MCPConnections
) -> None:
    first, pid = (await (await _tools(server, connections))["count"].ainvoke({})).split()
    second = await (await _tools(server, connections))["count"].ainvoke({})
    assert (first, second) == ("1", f"2 {pid}")


async def test_it_is_stopped_with_the_agent(server: MCPServerSpec) -> None:
    async with MCPConnections() as connections:
        pid = await _pid(await _tools(server, connections))
        assert _is_running(pid)
    assert not _is_running(pid)


async def test_it_is_stopped_once_removed(
    server: MCPServerSpec, connections: MCPConnections
) -> None:
    pid = await _pid(await _tools(server, connections))
    await discover_mcp_tools([], connections)
    assert not _is_running(pid)


async def test_it_is_started_again_after_it_ended(
    server: MCPServerSpec, connections: MCPConnections
) -> None:
    tools = await _tools(server, connections)
    pid = await _pid(tools)
    assert "Connection closed" in await tools["stop"].ainvoke({})
    results = await asyncio.gather(*(_pid(tools) for _ in range(3)))
    assert len(set(results)) == 1  # one new process, whoever asked first
    assert results[0] != pid


async def test_it_gets_its_variables_and_none_of_the_users_keys(
    server: MCPServerSpec, connections: MCPConnections, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    tools = await _tools(server.model_copy(update={"env": {"TOKEN": "t"}}), connections)
    assert await tools["variable"].ainvoke({"name": "TOKEN"}) == "t"
    assert await tools["variable"].ainvoke({"name": "ANTHROPIC_API_KEY"}) == "(unset)"


async def test_it_does_not_run_in_the_workspace(
    server: MCPServerSpec,
    connections: MCPConnections,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    tools = await _tools(server, connections)
    assert Path(await tools["folder"].ainvoke({})) == Path.home().resolve()


async def test_what_it_prints_stays_off_the_terminal(
    server: MCPServerSpec, connections: MCPConnections, capfd: pytest.CaptureFixture[str]
) -> None:
    await _pid(await _tools(server, connections))
    assert "a message for the terminal" not in capfd.readouterr().err


async def test_a_slow_start_does_not_hold_up_the_turn(
    server: MCPServerSpec,
    connections: MCPConnections,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(mcp_module, "_MCP_DISCOVERY_TIMEOUT", 0.2)
    slow = server.model_copy(update={"env": {"DELAY": "1"}})
    assert await _tools(slow, connections) == {}
    assert "still starting" in caplog.text
    monkeypatch.setattr(mcp_module, "_MCP_DISCOVERY_TIMEOUT", 20)
    assert "count" in await _tools(slow, connections)


async def test_closing_does_not_wait_for_a_server_still_starting(
    server: MCPServerSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mcp_module, "_MCP_DISCOVERY_TIMEOUT", 0.1)
    async with MCPConnections() as connections:
        await _tools(server.model_copy(update={"env": {"DELAY": "60"}}), connections)
        started = time.monotonic()
    assert time.monotonic() - started < 15


@pytest.mark.parametrize(
    ("command", "args", "reason"),
    [
        ("no-such-command-here", [], "no-such-command-here"),
        (sys.executable, ["-c", "raise SystemExit('bad token')"], "bad token"),
    ],
)
async def test_why_it_did_not_start(command: str, args: list[str], reason: str) -> None:
    broken = MCPServerSpec(name="b", transport=MCPTransport.STDIO, command=command, args=args)
    with pytest.raises(ConnectionError, match="didn't start") as raised:
        await check_mcp_server(broken)
    assert reason in str(raised.value)


async def test_the_log_leaves_out_the_arguments(
    connections: MCPConnections, caplog: pytest.LogCaptureFixture
) -> None:
    broken = MCPServerSpec(
        name="b", transport=MCPTransport.STDIO, command="no-such-command-here", args=["pa55"]
    )
    await discover_mcp_tools([broken], connections)
    assert "Failed to connect to MCP server 'b' (no-such-command-here)" in caplog.text
    assert "pa55" not in caplog.text


async def test_check_leaves_nothing_running(server: MCPServerSpec, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    script = Path(server.args[0])
    script.write_text(f"import os; open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n{_SERVER}")
    await check_mcp_server(server)
    assert not _is_running(int(pid_file.read_text()))


async def test_the_servers_that_cannot_be_reached_are_known_until_they_can(
    server: MCPServerSpec, connections: MCPConnections
) -> None:
    broken = MCPServerSpec(name="b", transport=MCPTransport.STDIO, command="no-such-command-here")
    await discover_mcp_tools([server, broken], connections)
    assert list(connections.unreachable) == ["b"]
    assert "didn't start" in connections.unreachable["b"]
    await discover_mcp_tools([server], connections)
    assert connections.unreachable == {}
