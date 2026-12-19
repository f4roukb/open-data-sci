"""Where the agent finds the MCP servers it may connect to."""

import logging
from abc import ABC, abstractmethod
from typing import Any, override

from pydantic import ValidationError

from opendatasci.entities.mcp import MCPServerSpec, MCPTransport

logger = logging.getLogger(__name__)

# What other MCP clients call the "http" transport in their mcp.json.
_TRANSPORT_ALIASES = dict.fromkeys(
    ("streamable-http", "streamable_http", "streamableHttp"), MCPTransport.HTTP
)


def parse_mcp_servers(data: dict[str, Any]) -> list[MCPServerSpec]:
    """The servers of a decoded ``mcp.json`` document.

    An invalid entry is left out with a logged warning, rather than given
    settings its author didn't ask for.
    """
    servers: dict[str, Any] = data.get("mcpServers", {})
    specs: list[MCPServerSpec] = []
    for name, entry in servers.items():
        if not isinstance(entry, dict) or "url" not in entry:
            logger.warning("MCP server %r left out: it has no url", name)
            continue
        transport = entry.get("type", entry.get("transport"))
        if isinstance(transport, str):
            transport = _TRANSPORT_ALIASES.get(transport, transport)
        fields = {
            "transport": transport,
            **{key: entry.get(key) for key in ("url", "headers", "available_to", "modes")},
        }
        try:
            specs.append(
                MCPServerSpec(
                    name=name, **{key: value for key, value in fields.items() if value is not None}
                )
            )
        except ValidationError as exc:
            logger.warning("MCP server %r left out: %s", name, exc)
    return specs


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
