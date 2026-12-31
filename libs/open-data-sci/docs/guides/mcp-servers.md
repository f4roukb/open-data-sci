# MCP servers

[MCP](https://modelcontextprotocol.io) servers give the agent more tools: your issue tracker, your company's documents, an internal API. List them in the desktop settings:

```python
from opendatasci import OpenDataSciConfig, create_desktop_agent
from opendatasci.configs import DesktopConfig
from opendatasci.tools import MCPServerSpec

docs = MCPServerSpec(name="docs", url="http://localhost:3000/mcp")
config = OpenDataSciConfig(desktop=DesktopConfig(mcp_servers=[docs]))

async with create_desktop_agent("sales.csv", config=config) as agent:
    ...
```

The agent asks each server for its tools at the start of every turn, so it notices when they change.

## Remote servers

A remote server has a `url`, and `headers` if it needs credentials:

```python
import os

from opendatasci.tools import MCPServerSpec

token = os.environ["GITHUB_TOKEN"]
github = MCPServerSpec(
    name="github",
    url="https://api.githubcopilot.com/mcp/",
    headers={"Authorization": f"Bearer {token}"},
)
```

For a server that uses the older SSE transport, add `transport="sse"`.

## Local servers

A local server is a program that the agent starts, and stops when it closes:

```python
from opendatasci.tools import MCPServerSpec

files = MCPServerSpec(
    name="files",
    command="npx",
    args=["-y", "@modelcontextprotocol/server-filesystem", "/home/me/reports"],
)
```

It runs in your home folder, so give full paths. It doesn't get your environment variables, apart from a few such as `PATH`: pass the ones it needs in `env`.

If it is slow to start, for example while `npx` downloads it, its tools join at a later turn.

!!! warning "A local server runs as you, outside the sandbox"
    Only add servers you trust. For your safety, environment variables and `.env` can't add one: use code or a YAML file.

## Choose who gets the tools

A server's tools go to the main agent, in every [mode](tools.md#modes). Change that with `available_to` and `modes`:

```python
from opendatasci.tools import AgentMode, MCPAudience, MCPServerSpec

docs = MCPServerSpec(
    name="docs",
    url="http://localhost:3000/mcp",
    available_to=MCPAudience.ALL,  # its workers too
)
apps = MCPServerSpec(
    name="apps",
    url="http://localhost:4000/mcp",
    modes=[AgentMode.COMPUTER_USE],
)
```

`modes` concerns the main agent only: workers have no modes.

## When a server is down

The agent works without its tools until it is back, and knows that they are missing. To tell your user:

```python
from opendatasci import Agent


def warn(agent: Agent) -> None:
    for name, reason in agent.unreachable_mcp_servers.items():
        print(f"{name} is unavailable: {reason}")
```

## Provide servers from your own store

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) takes a `mcp_server_store`, which it asks for the servers at every turn. Use `StaticMCPServerStore` for a fixed list, [`S3MCPServerStore`](../api/cloud.md#mcp-servers-s3mcpserverstore) for a list per tenant on AWS, or write your own:

```python
from collections.abc import Awaitable, Callable

from opendatasci.integrations import BaseMCPServerStore
from opendatasci.tools import MCPServerSpec


class CRMServerStore(BaseMCPServerStore):
    """One server, reached with a token that is renewed as needed."""

    def __init__(self, get_token: Callable[[], Awaitable[str]]) -> None:
        self._get_token = get_token

    async def list_servers(self) -> list[MCPServerSpec]:
        token = await self._get_token()
        return [
            MCPServerSpec(
                name="crm",
                url="https://crm.example.com/mcp",
                headers={"Authorization": f"Bearer {token}"},
            )
        ]
```

If you serve several tenants, give each agent a store with only its tenant's servers.

## Reference

::: opendatasci.tools.MCPServerSpec
    options:
      members:
        - address
        - for_agent
        - for_workers

::: opendatasci.tools.MCPTransport

::: opendatasci.tools.MCPAudience

::: opendatasci.integrations.BaseMCPServerStore

::: opendatasci.integrations.StaticMCPServerStore
