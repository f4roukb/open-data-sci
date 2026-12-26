"""The MCP servers an agent may connect to."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from opendatasci.entities.modes import AgentMode


class MCPTransport(StrEnum):
    """The remote MCP transports this client speaks."""

    HTTP = "http"
    SSE = "sse"


class MCPAudience(StrEnum):
    """Who an MCP server's tools are available to."""

    AGENT = "agent"
    WORKERS = "workers"
    ALL = "all"


class MCPServerSpec(BaseModel):
    """One configured MCP server: how to connect to it, what to call it, who
    its tools are available to (the main agent only by default), and the main
    agent's modes they are offered in (every mode by default)."""

    # Errors leave out what they are about: the headers may hold credentials.
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    name: str
    url: str
    transport: MCPTransport = MCPTransport.HTTP
    headers: dict[str, str] = Field(default_factory=dict, repr=False)  # may hold credentials
    available_to: MCPAudience = MCPAudience.AGENT
    modes: frozenset[AgentMode] = frozenset(AgentMode)

    @property
    def for_agent(self) -> bool:
        """Whether the main agent gets the server's tools."""
        return self.available_to is not MCPAudience.WORKERS

    @property
    def for_workers(self) -> bool:
        """Whether the workers the agent starts get the server's tools."""
        return self.available_to is not MCPAudience.AGENT
