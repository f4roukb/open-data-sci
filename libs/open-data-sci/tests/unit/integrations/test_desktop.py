"""Unit tests for opendatasci.integrations.desktop (the desktop's mcp.json)."""

import json
from pathlib import Path

import pytest

import opendatasci.integrations.desktop as desktop
from opendatasci.entities.mcp import MCPServerSpec, MCPTransport
from opendatasci.integrations.desktop import (
    load_global_mcp_servers,
    load_named_mcp_servers,
    save_global_mcp_servers,
)

# ---------------------------------------------------------------------------
# load_global_mcp_servers / save_global_mcp_servers
# ---------------------------------------------------------------------------


@pytest.fixture
def _global_mcp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the module's global MCP config path at a scratch file."""
    config_path = tmp_path / "integrations" / "mcp.json"
    monkeypatch.setattr(desktop, "_MCP_GLOBAL_CONFIG_PATH", config_path)
    return config_path


class TestLoadGlobalMcpServers:
    def test_returns_empty_list_when_file_absent(self, _global_mcp_path: Path) -> None:
        assert load_global_mcp_servers() == []

    def test_returns_specs_from_valid_config(self, _global_mcp_path: Path) -> None:
        _global_mcp_path.parent.mkdir(parents=True)
        config = {
            "mcpServers": {
                "server-a": {"url": "http://localhost:8080"},
                "server-b": {"url": "http://localhost:9000", "type": "sse"},
            }
        }
        _global_mcp_path.write_text(json.dumps(config))
        result = load_global_mcp_servers()
        assert MCPServerSpec(name="server-a", url="http://localhost:8080") in result
        assert (
            MCPServerSpec(name="server-b", url="http://localhost:9000", transport=MCPTransport.SSE)
            in result
        )

    def test_returns_empty_list_for_malformed_json(self, _global_mcp_path: Path) -> None:
        _global_mcp_path.parent.mkdir(parents=True)
        _global_mcp_path.write_text("not valid json {{{")
        assert load_global_mcp_servers() == []

    def test_warns_about_malformed_json(
        self, _global_mcp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _global_mcp_path.parent.mkdir(parents=True)
        _global_mcp_path.write_text("not valid json")
        load_global_mcp_servers()
        assert "Failed to parse" in caplog.text


class TestSaveGlobalMcpServers:
    def test_writes_url_type_and_headers(self, _global_mcp_path: Path) -> None:
        servers = [
            MCPServerSpec(
                name="server-a",
                url="http://localhost:8080",
                transport=MCPTransport.SSE,
                headers={"X-Api-Key": "secret"},
            )
        ]
        save_global_mcp_servers(servers)
        data = json.loads(_global_mcp_path.read_text())
        entry = data["mcpServers"]["server-a"]
        assert entry["url"] == "http://localhost:8080"
        assert entry["type"] == "sse"
        assert entry["headers"] == {"X-Api-Key": "secret"}

    def test_omits_headers_key_when_empty(self, _global_mcp_path: Path) -> None:
        save_global_mcp_servers([MCPServerSpec(name="a", url="http://x")])
        data = json.loads(_global_mcp_path.read_text())
        assert "headers" not in data["mcpServers"]["a"]

    def test_round_trips_through_load(self, _global_mcp_path: Path) -> None:
        servers = [MCPServerSpec(name="a", url="http://x", transport=MCPTransport.SSE)]
        save_global_mcp_servers(servers)
        assert load_global_mcp_servers() == servers

    def test_writes_the_modes_of_a_server_unless_every_one(self, _global_mcp_path: Path) -> None:
        servers = [
            MCPServerSpec(name="a", url="http://a"),
            MCPServerSpec(name="b", url="http://b", modes={"notebook", "plan"}),  # type: ignore[arg-type]
            MCPServerSpec(name="c", url="http://c", modes=frozenset()),
        ]
        save_global_mcp_servers(servers)
        saved = json.loads(_global_mcp_path.read_text())["mcpServers"]
        assert "modes" not in saved["a"]
        assert saved["b"]["modes"] == ["plan", "notebook"]
        assert saved["c"]["modes"] == []
        assert load_global_mcp_servers() == servers

    def test_saves_who_a_server_is_for_unless_the_agent_only(self, _global_mcp_path: Path) -> None:
        servers = [
            MCPServerSpec(name="a", url="http://a"),
            MCPServerSpec(name="b", url="http://b", available_to="all"),
        ]
        save_global_mcp_servers(servers)
        saved = json.loads(_global_mcp_path.read_text())["mcpServers"]
        assert "available_to" not in saved["a"]
        assert saved["b"]["available_to"] == "all"
        assert load_global_mcp_servers() == servers

    def test_a_server_run_by_a_command_round_trips(self, _global_mcp_path: Path) -> None:
        server = MCPServerSpec(
            name="local",
            transport=MCPTransport.STDIO,
            command="npx",
            args=["-y", "x"],
            env={"KEY": "v"},
        )
        save_global_mcp_servers([server])
        assert json.loads(_global_mcp_path.read_text())["mcpServers"]["local"] == {
            "type": "stdio",
            "command": "npx",
            "args": ["-y", "x"],
            "env": {"KEY": "v"},
        }
        assert load_global_mcp_servers() == [server]

    def test_keeps_the_entries_left_out_on_load(self, _global_mcp_path: Path) -> None:
        left_out = {
            "typo": {"url": "http://t", "type": "htpp"},
            "both": {"url": "u", "command": "npx"},
        }
        _global_mcp_path.parent.mkdir(parents=True)
        _global_mcp_path.write_text(
            json.dumps({"mcpServers": {**left_out, "old": {"url": "http://old"}}})
        )
        save_global_mcp_servers([MCPServerSpec(name="a", url="http://a")])
        saved = json.loads(_global_mcp_path.read_text())["mcpServers"]
        assert saved == {**left_out, "a": {"url": "http://a", "type": "http"}}


class TestLoadNamedMcpServers:
    def test_raises_for_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_named_mcp_servers(tmp_path / "nope.json")

    def test_reads_specs(self, tmp_path: Path) -> None:
        config_path = tmp_path / "mcp.json"
        config_path.write_text(json.dumps({"mcpServers": {"a": {"url": "http://x"}}}))
        assert load_named_mcp_servers(config_path) == [MCPServerSpec(name="a", url="http://x")]
