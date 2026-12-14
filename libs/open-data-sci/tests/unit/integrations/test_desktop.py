"""Unit tests for opendatasci.integrations.desktop (the desktop's mcp.json)."""

import json
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pytest

import opendatasci.integrations.desktop as desktop
from opendatasci.integrations.desktop import (
    load_global_mcp_servers,
    load_named_mcp_servers,
    save_global_mcp_servers,
)
from opendatasci.tools.mcp import MCPServerSpec, MCPTransport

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

    def test_prints_warning_for_malformed_json(self, _global_mcp_path: Path) -> None:
        _global_mcp_path.parent.mkdir(parents=True)
        _global_mcp_path.write_text("not valid json")
        captured = StringIO()
        with patch("sys.stderr", captured):
            load_global_mcp_servers()
        assert "Warning" in captured.getvalue()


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

    def test_writes_only_the_modes_a_server_is_off_in(self, _global_mcp_path: Path) -> None:
        server = MCPServerSpec(name="a", url="http://x", enable_in_plan_mode=False)
        save_global_mcp_servers([server])
        entry = json.loads(_global_mcp_path.read_text())["mcpServers"]["a"]
        assert entry == {"url": "http://x", "type": "http", "enable_in_plan_mode": False}

    def test_mode_flags_round_trip_through_load(self, _global_mcp_path: Path) -> None:
        servers = [
            MCPServerSpec(
                name="a",
                url="http://x",
                enable_in_execution_mode=False,
                enable_in_plan_mode=False,
                enable_in_self_review_mode=False,
                enable_in_notebook_mode=False,
            )
        ]
        save_global_mcp_servers(servers)
        assert load_global_mcp_servers() == servers


class TestLoadNamedMcpServers:
    def test_raises_for_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_named_mcp_servers(tmp_path / "nope.json")

    def test_reads_specs(self, tmp_path: Path) -> None:
        config_path = tmp_path / "mcp.json"
        config_path.write_text(json.dumps({"mcpServers": {"a": {"url": "http://x"}}}))
        assert load_named_mcp_servers(config_path) == [MCPServerSpec(name="a", url="http://x")]
