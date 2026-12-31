# Serve over A2A

[A2A](https://a2a-protocol.org) is an open protocol for agents to give each other work. Serve your agent over it, and any A2A client can use it.

```bash
pip install "open-data-sci[a2a,anthropic]" uvicorn
```

You get routes to add to a web app of your own, in Starlette or FastAPI:

```python
from starlette.applications import Starlette

from opendatasci import Agent, create_desktop_agent
from opendatasci.api.a2a import agent_card, create_a2a_routes


def build_agent(tenant: str, context_id: str) -> Agent:
    return create_desktop_agent("data/", session_id=context_id)


card = agent_card(url="http://localhost:8080/a2a")
app = Starlette(routes=create_a2a_routes(build_agent, card, rpc_url="/a2a"))
```

[Build the agent's Python environment](../guides/python-environment.md#build-it) if this machine doesn't have it yet. Then save this as `service.py`, start it with `uvicorn service:app --port 8080`, and see its card at `http://localhost:8080/.well-known/agent-card.json`. The card tells clients what the agent does and where to reach it.

This agent serves one user, on your machine. For more, [authenticate your callers](#authenticate-your-callers) and give each tenant [an agent of its own](tenants.md).

With FastAPI, add the routes with `app.router.routes.extend(create_a2a_routes(...))`. The [examples](https://github.com/f4roukb/open-data-sci/tree/main/libs/open-data-sci/examples/api) have a complete FastAPI app and a client.

## What clients see

| In A2A | Here |
|---|---|
| `contextId` | The conversation. Messages with the same one continue it |
| A message | Starts a turn |
| `working` | The agent uses a tool. Clients that stream see each one |
| `input-required` | The agent [asks something](../guides/questions-and-approvals.md). The next message on the task is the answer. For an approval, `yes` approves and anything else refuses |
| `completed` | The answer is in the artifact `response` |
| `failed` | The status message says why |

`build_agent` is called for each message, and the agent is closed when its turn ends or pauses. So whatever must last from one message to the next belongs in the stores you give it.

## Authenticate your callers

A client writes the `tenant` of its request itself. Decide it from the caller's credentials instead, with a context builder:

```python
from a2a.server.context import ServerCallContext
from a2a.server.routes import DefaultServerCallContextBuilder
from starlette.exceptions import HTTPException
from starlette.requests import Request


class TenantFromToken(DefaultServerCallContextBuilder):
    def __init__(self, tenants: dict[str, str]) -> None:
        self._tenants = tenants  # token to tenant

    def build(self, request: Request) -> ServerCallContext:
        header = request.headers.get("Authorization", "")
        tenant = self._tenants.get(header.removeprefix("Bearer "))
        if tenant is None:
            raise HTTPException(401)
        context = super().build(request)
        context.tenant = tenant
        return context
```

Pass it as `create_a2a_routes(..., context_builder=TenantFromToken(tenants))`. In your app, check a signed token or ask your identity provider rather than read a dictionary.

`build_agent` then gets that tenant, and a request that names another one is refused. The card stays public, so that clients can find the agent.

## Run several copies

Any copy of the service can take any message, if they share:

- **The conversations,** with a [checkpointer](../guides/saved-conversations.md#save-them-somewhere-else) such as [DynamoDB's](aws.md).
- **The A2A tasks,** with `create_a2a_routes(..., task_store=...)`. The A2A SDK has a `DatabaseTaskStore` for SQL databases. By default, tasks are in the process's memory.

Tasks are kept per tenant in any store: one tenant can't see another's.

## Reference

::: opendatasci.api.a2a.create_a2a_routes

::: opendatasci.api.a2a.agent_card
