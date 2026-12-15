"""Where the agent finds the MCP servers it may connect to."""

from abc import ABC, abstractmethod
from typing import override

from opendatasci.tools.mcp import MCPServerSpec


class BaseMCPServerStore(ABC):
    """The MCP servers an agent may connect to, with their credentials.

    The agent asks at the start of every turn, so servers added, removed or
    given new credentials are picked up without rebuilding it. A service
    serving several tenants gives each agent a store holding only its
    tenant's servers.
    """

    @abstractmethod
    async def list_servers(self) -> list[MCPServerSpec]:
        """Return the servers, ready to connect to (credentials resolved)."""


class StaticMCPServerStore(BaseMCPServerStore):
    """A fixed list of servers; the desktop's, from ``OpenDataSciConfig.mcp_servers``."""

    def __init__(self, servers: list[MCPServerSpec] | None = None) -> None:
        self._servers = list(servers or [])

    @override
    async def list_servers(self) -> list[MCPServerSpec]:
        return list(self._servers)
