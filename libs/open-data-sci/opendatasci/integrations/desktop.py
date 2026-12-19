"""The desktop's MCP servers: ``~/.opendatasci/integrations/mcp.json``, edited from the TUI."""

import json
import sys
from pathlib import Path

from opendatasci._utils.fs_utils import opendatasci_home_dir
from opendatasci.modes import AgentMode
from opendatasci.tools.mcp import (
    MCPAudience,
    MCPServerSpec,
    parse_mcp_servers,
)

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
                }
            }
        }

    ``type`` defaults to ``"http"`` and ``headers`` defaults to ``{}`` when
    omitted. ``available_to`` (``"agent"``, ``"workers"`` or ``"all"``) says who
    gets the server's tools, by default the main agent only. ``modes`` lists the
    main agent's modes (:class:`~opendatasci.modes.AgentMode`) they are offered in,
    by default every one. Returns an empty list when the file is absent, empty, or
    malformed (a warning is printed to stderr in the latter case).
    """
    config_path = _MCP_GLOBAL_CONFIG_PATH
    if not config_path.exists():
        return []

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return parse_mcp_servers(data)
    except Exception as exc:
        print(
            f"Warning: Failed to parse {config_path}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return []


def save_global_mcp_servers(servers: list[MCPServerSpec]) -> None:
    """Write *servers* to ``~/.opendatasci/integrations/mcp.json``.

    Replaces the file's whole ``mcpServers`` block, creating the
    ``integrations`` directory if needed.
    """
    config_path = _MCP_GLOBAL_CONFIG_PATH
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "mcpServers": {
            server.name: {
                "url": server.url,
                "type": server.transport.value,
                **({"headers": server.headers} if server.headers else {}),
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
    return parse_mcp_servers(data)
