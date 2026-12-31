"""The MCP servers an agent may connect to."""

import json
import shlex
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from opendatasci.entities.modes import AgentMode


class MCPTransport(StrEnum):
    """How to reach an MCP server.

    Attributes:
        HTTP: At a URL, over Streamable HTTP.
        SSE: At a URL, over the older Server-Sent Events.
        STDIO: By running a command.
    """

    HTTP = "http"
    SSE = "sse"
    STDIO = "stdio"


# What other MCP clients call the "http" transport in their mcp.json.
_TRANSPORT_ALIASES = dict.fromkeys(
    ("streamable-http", "streamable_http", "streamableHttp"), MCPTransport.HTTP
)


class MCPAudience(StrEnum):
    """Who gets an MCP server's tools.

    Attributes:
        AGENT: The main agent.
        WORKERS: The workers it starts.
        ALL: Both.
    """

    AGENT = "agent"
    WORKERS = "workers"
    ALL = "all"


class MCPServerSpec(BaseModel):
    """An MCP server, remote (it has a ``url``) or local (it has a ``command``).

    A local server runs on this machine as the user, outside the sandbox.

    Attributes:
        name: What to call it.
        url: Where a remote server is.
        transport: How to reach it: ``http`` for a ``url`` and ``stdio`` for a
            ``command``, unless given. May be given as ``type``, its name in
            ``mcp.json`` files.
        headers: Sent to a remote server, e.g. its credentials.
        command: The program that is a local server.
        args: The arguments of ``command``.
        env: Environment variables for ``command``. It gets few others.
        available_to: Who gets its tools: the main agent, unless given.
        modes: The main agent's modes they are offered in: all, unless given.
    """

    # Errors leave out what they are about: the headers may hold credentials.
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    name: str
    url: str = ""
    transport: MCPTransport = MCPTransport.HTTP
    # These may hold credentials.
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    command: str = ""
    args: list[str] = Field(default_factory=list, repr=False)
    env: dict[str, str] = Field(default_factory=dict, repr=False)
    available_to: MCPAudience = MCPAudience.AGENT
    modes: frozenset[AgentMode] = frozenset(AgentMode)

    @model_validator(mode="before")
    @classmethod
    def _read_transport(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "type" in data:
            if "transport" in data:
                raise ValueError("give 'type' or 'transport', not both")
            data["transport"] = data.pop("type")
        if "transport" in data:
            transport = data["transport"]
            if isinstance(transport, str):
                data["transport"] = _TRANSPORT_ALIASES.get(transport, transport)
        elif data.get("command"):
            data["transport"] = MCPTransport.STDIO
        return data

    @model_validator(mode="after")
    def _check_address(self) -> "MCPServerSpec":
        if self.transport is MCPTransport.STDIO:
            if not self.command or self.url or self.headers:
                raise ValueError("a stdio server has a 'command', and no 'url' or 'headers'")
        elif not self.url or self.command or self.args or self.env:
            raise ValueError(
                f"an {self.transport.value} server has a 'url', and no 'command', 'args' or 'env'"
            )
        return self

    @property
    def address(self) -> str:
        """Where the server is, for the user: its URL, or the command that runs it."""
        return self.url or shlex.join([self.command, *self.args])

    @property
    def identity(self) -> str:
        """What tells the server from the others, whatever their names. It may hold
        credentials: don't show or log it."""
        return self.url or json.dumps([self.command, self.args, sorted(self.env.items())])

    @property
    def for_agent(self) -> bool:
        """Whether the main agent gets the server's tools."""
        return self.available_to is not MCPAudience.WORKERS

    @property
    def for_workers(self) -> bool:
        """Whether the workers the agent starts get the server's tools."""
        return self.available_to is not MCPAudience.AGENT
