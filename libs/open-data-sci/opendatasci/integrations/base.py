"""Where the agent finds the MCP servers it may connect to."""

import logging
from abc import ABC, abstractmethod
from typing import Any, override

from pydantic import ValidationError

from opendatasci.entities.mcp import MCPServerSpec

logger = logging.getLogger(__name__)

# What is read from an entry, besides its transport.
_FIELDS = ("url", "headers", "command", "args", "env", "available_to", "modes")


def parse_mcp_servers(data: dict[str, Any], *, allow_commands: bool = False) -> list[MCPServerSpec]:
    """The servers of a decoded ``mcp.json`` document.

    An invalid entry is left out with a logged warning, rather than given
    settings its author didn't ask for. So is one that runs a command, unless
    *allow_commands*: only for a document written by the user of this machine.
    """
    servers: dict[str, Any] = data.get("mcpServers", {})
    specs: list[MCPServerSpec] = []
    for name, entry in servers.items():
        if not isinstance(entry, dict) or not ("url" in entry or "command" in entry):
            logger.warning("MCP server %r left out: it has no url or command", name)
            continue
        fields = {
            "transport": entry.get("type", entry.get("transport")),
            **{key: entry.get(key) for key in _FIELDS},
        }
        try:
            spec = MCPServerSpec(
                name=name, **{key: value for key, value in fields.items() if value is not None}
            )
        except ValidationError as exc:
            logger.warning("MCP server %r left out: %s", name, exc)
            continue
        if spec.command and not allow_commands:
            logger.warning(
                "MCP server %r left out: servers that run a command aren't allowed", name
            )
            continue
        specs.append(spec)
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
    """A fixed list of servers. ``create_desktop_agent`` uses it for ``DesktopConfig.mcp_servers``."""

    def __init__(self, servers: list[MCPServerSpec] | None = None) -> None:
        self._servers = list(servers or [])

    @override
    async def list_servers(self) -> list[MCPServerSpec]:
        return list(self._servers)
