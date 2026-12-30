"""The desktop's MCP servers: ``~/.opendatasci/integrations/mcp.json``, edited from the TUI."""

import json
import logging
from pathlib import Path
from typing import Any

from opendatasci._utils.fs_utils import opendatasci_home_dir
from opendatasci.entities.mcp import MCPAudience, MCPServerSpec
from opendatasci.entities.modes import AgentMode
from opendatasci.integrations.base import parse_mcp_servers

logger = logging.getLogger(__name__)

_MCP_GLOBAL_CONFIG_PATH = opendatasci_home_dir() / "integrations" / "mcp.json"


def load_global_mcp_servers() -> list[MCPServerSpec]:
    """Read the configured MCP servers from ``~/.opendatasci/integrations/mcp.json``.

    The file format mirrors the Cursor/VS Code ``mcp.json`` convention::

        {
            "mcpServers": {
                "my-server": {
                    "url": "http://localhost:8080",
                    "type": "http",
                    "headers": {"Authorization": "Bearer ..."}
                },
                "another": {
                    "url": "http://localhost:9000",
                    "type": "sse",
                    "available_to": "all",
                    "modes": ["plan", "notebook"]
                },
                "local": {
                    "command": "npx",
                    "args": ["-y", "some-mcp-server"],
                    "env": {"API_KEY": "..."}
                }
            }
        }

    ``type`` defaults to ``"stdio"`` for a server with a ``command``, and to
    ``"http"`` otherwise. ``headers``, ``args`` and ``env`` may be omitted. ``available_to`` (``"agent"``, ``"workers"`` or ``"all"``) says who
    gets the server's tools, by default the main agent only. ``modes`` lists the
    main agent's modes (:class:`~opendatasci.entities.modes.AgentMode`) they are offered in,
    by default every one. An invalid entry is left out, with a logged warning.
    Returns an empty list when the file is absent, empty, or malformed (with a
    logged warning in the latter case).
    """
    config_path = _MCP_GLOBAL_CONFIG_PATH
    if not config_path.exists():
        return []

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return parse_mcp_servers(data, allow_commands=True)
    except Exception as exc:
        logger.warning("Failed to parse %s: %s: %s", config_path, type(exc).__name__, exc)
        return []


def save_global_mcp_servers(servers: list[MCPServerSpec]) -> None:
    """Write *servers* to ``~/.opendatasci/integrations/mcp.json``.

    Replaces the servers in the file's ``mcpServers`` block, but keeps the
    invalid entries left out on load, for the user to fix. Creates the ``integrations`` directory if needed.
    """
    config_path = _MCP_GLOBAL_CONFIG_PATH
    left_out = _entries_left_out(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "mcpServers": left_out
        | {
            server.name: {
                "type": server.transport.value,
                **{
                    key: value
                    for key in ("url", "headers", "command", "args", "env")
                    if (value := getattr(server, key))
                },
                **(
                    {"available_to": server.available_to.value}
                    if server.available_to is not MCPAudience.AGENT
                    else {}
                ),
                **(
                    {"modes": [mode.value for mode in AgentMode if mode in server.modes]}
                    if server.modes != set(AgentMode)
                    else {}
                ),
            }
            for server in servers
        }
    }
    config_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _entries_left_out(config_path: Path) -> dict[str, Any]:
    """The entries of *config_path* that :func:`load_global_mcp_servers` leaves out."""
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        loaded = {server.name for server in parse_mcp_servers(data, allow_commands=True)}
        return {name: e for name, e in data.get("mcpServers", {}).items() if name not in loaded}
    except (OSError, ValueError, AttributeError):
        return {}


def load_named_mcp_servers(config_path: Path) -> list[MCPServerSpec]:
    """Read the configured MCP servers from an ``mcp.json``-formatted file at *config_path*.

    Unlike :func:`load_global_mcp_servers`, this reads *config_path*
    directly (it is not resolved relative to the global ``integrations``
    directory) and raises on a missing or malformed file instead of
    degrading to an empty list — callers driving an interactive picker want
    to show the user why the file couldn't be used.
    """
    if not config_path.is_file():
        raise FileNotFoundError(f"No such file: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return parse_mcp_servers(data, allow_commands=True)
