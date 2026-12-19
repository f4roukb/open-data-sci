"""Unit tests for opendatasci.integrations.base."""

from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.integrations.base import StaticMCPServerStore


class TestStaticMCPServerStore:
    async def test_lists_its_servers(self) -> None:
        servers = [MCPServerSpec(name="a", url="http://a")]
        assert await StaticMCPServerStore(servers).list_servers() == servers

    async def test_none_by_default(self) -> None:
        assert await StaticMCPServerStore().list_servers() == []
