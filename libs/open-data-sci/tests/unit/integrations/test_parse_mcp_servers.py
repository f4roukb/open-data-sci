"""Unit tests for opendatasci.integrations.base."""

from typing import Any

import pytest

from opendatasci.entities.mcp import MCPAudience, MCPServerSpec, MCPTransport
from opendatasci.entities.modes import AgentMode
from opendatasci.integrations.base import parse_mcp_servers

# ---------------------------------------------------------------------------
# parse_mcp_servers
# ---------------------------------------------------------------------------


class TestParseMcpServers:
    def test_defaults_to_http_transport(self) -> None:
        data = {"mcpServers": {"a": {"url": "http://localhost:8080"}}}
        specs = parse_mcp_servers(data)
        assert specs == [MCPServerSpec(name="a", url="http://localhost:8080")]
        assert specs[0].transport is MCPTransport.HTTP

    def test_reads_sse_transport(self) -> None:
        data = {"mcpServers": {"a": {"url": "http://localhost:8080", "type": "sse"}}}
        specs = parse_mcp_servers(data)
        assert specs[0].transport is MCPTransport.SSE

    @pytest.mark.parametrize("name", ["streamable-http", "streamable_http", "streamableHttp"])
    def test_reads_the_other_names_of_the_http_transport(self, name: str) -> None:
        [spec] = parse_mcp_servers({"mcpServers": {"a": {"url": "http://a", "type": name}}})
        assert spec.transport is MCPTransport.HTTP

    @pytest.mark.parametrize(
        "invalid",
        [
            {"type": "stdio"},
            {"available_to": "everyone"},
            {"available_to": ["all"]},
            {"modes": ["plan", "unknown"]},
            {"modes": "plan"},
            {"headers": "Bearer top-secret"},
            {"headers": {"Authorization": ["top-secret"]}},
        ],
    )
    def test_an_invalid_entry_is_left_out_with_a_warning(
        self, invalid: dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        servers = {"a": {"url": "http://a", **invalid}, "b": {"url": "http://b"}}
        assert [spec.name for spec in parse_mcp_servers({"mcpServers": servers})] == ["b"]
        assert "MCP server 'a' left out" in caplog.text
        assert "top-secret" not in caplog.text

    def test_reads_headers(self) -> None:
        data = {
            "mcpServers": {
                "a": {"url": "http://localhost:8080", "headers": {"Authorization": "Bearer x"}}
            }
        }
        specs = parse_mcp_servers(data)
        assert specs[0].headers == {"Authorization": "Bearer x"}

    def test_missing_headers_defaults_to_empty_dict(self) -> None:
        data = {"mcpServers": {"a": {"url": "http://localhost:8080"}}}
        specs = parse_mcp_servers(data)
        assert specs[0].headers == {}

    def test_skips_entries_without_url_key(self) -> None:
        data = {"mcpServers": {"no-url": {"host": "localhost"}}}
        assert parse_mcp_servers(data) == []

    def test_no_mcp_servers_key_returns_empty(self) -> None:
        assert parse_mcp_servers({"other": {}}) == []

    def test_servers_are_enabled_in_every_mode_by_default(self) -> None:
        [spec] = parse_mcp_servers({"mcpServers": {"a": {"url": "http://localhost:8080"}}})
        assert spec.modes == set(AgentMode)

    @pytest.mark.parametrize(
        ("listed", "expected"),
        [
            (["execution", "plan"], {AgentMode.EXECUTION, AgentMode.PLAN}),
            ([], set()),
            (None, set(AgentMode)),
        ],
    )
    def test_reads_the_modes(self, listed: object, expected: set[AgentMode]) -> None:
        entry = {"url": "http://localhost:8080", "modes": listed}
        [spec] = parse_mcp_servers({"mcpServers": {"a": entry}})
        assert spec.modes == expected

    @pytest.mark.parametrize(
        ("entry", "expected"),
        [
            ({}, MCPAudience.AGENT),
            ({"available_to": "workers"}, MCPAudience.WORKERS),
            ({"available_to": "all"}, MCPAudience.ALL),
        ],
    )
    def test_reads_who_a_server_is_for(self, entry: dict[str, Any], expected: MCPAudience) -> None:
        data = {"mcpServers": {"a": {"url": "http://localhost:8080", **entry}}}
        [spec] = parse_mcp_servers(data)
        assert spec.available_to is expected

    def test_who_each_audience_includes(self) -> None:
        offered = {
            audience: (spec.for_agent, spec.for_workers)
            for audience in MCPAudience
            for spec in [MCPServerSpec(name="a", url="http://a", available_to=audience)]
        }
        assert offered == {
            MCPAudience.AGENT: (True, False),
            MCPAudience.WORKERS: (False, True),
            MCPAudience.ALL: (True, True),
        }
