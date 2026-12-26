# Serving over A2A

`opendatasci.api.a2a` exposes an agent over the [A2A protocol](https://a2a-protocol.org), so other agents and A2A clients can send it work. It returns Starlette routes to mount in **your own** ASGI app — Starlette, FastAPI, or anything that accepts Starlette routes — rather than running a server of its own. Install the `a2a` extra, with those of your agent:

```bash
pip install "open-data-sci[a2a,desktop,anthropic]"
```

The routes serve the Agent Card at `/.well-known/agent-card.json` and the JSON-RPC binding (`SendMessage`, `SendStreamingMessage`, `GetTask`, `CancelTask`, ...) at `rpc_url`.

```python
from starlette.applications import Starlette

from opendatasci import Agent, create_desktop_agent
from opendatasci.api.a2a import agent_card, create_a2a_routes


def build_agent(tenant: str, context_id: str) -> Agent:
    # Called once per request; the A2A contextId is the agent's session.
    return create_desktop_agent("data/", session_id=context_id)  # one tenant: the OS user


routes = create_a2a_routes(
    build_agent,
    agent_card(url="https://agents.example.com/a2a"),
    rpc_url="/a2a",
)
app = Starlette(routes=routes)  # FastAPI: app.router.routes.extend(routes)
```

See [`examples/api/`](https://github.com/f4roukb/open-data-sci/tree/main/libs/open-data-sci/examples/api) for a complete FastAPI app built on these routes ([local](https://github.com/f4roukb/open-data-sci/blob/main/libs/open-data-sci/examples/api/040_fastapi_a2a_local.py) and [AWS](https://github.com/f4roukb/open-data-sci/blob/main/libs/open-data-sci/examples/api/041_fastapi_a2a_aws.py) variants) and a small client.

## How A2A maps onto the agent

| A2A | OpenDataSci |
|---|---|
| `tenant` | First argument of your agent factory: pick the tenant's workspace and stores, and pass it as `Agent(tenant_id=...)`. A2A tasks are kept per tenant |
| `contextId` | The session (`session_id`): messages in one context continue one conversation |
| Message on a new task | A turn (`Agent.astream`) |
| Tool calls during the turn | `working` status updates (streamed with `SendStreamingMessage`) |
| Final answer | A `response` artifact, then `completed` |
| Agent error | `failed`, with the error as the status message |
| A question, or an approval the agent asks for (a command, a notebook cell) | `input-required`; the client's next message on the task answers it (`yes`/`no` for approvals) |

## Stateless deployment

Each request builds a fresh agent from your factory and closes it when the turn ends or pauses for input, so the service keeps no state of its own — as long as the agent's state lives in shared stores. For several replicas, build the agent with stores partitioned by `tenant` and keyed by `context_id` (a shared checkpointer in particular, so a conversation paused for input on one replica resumes on another), and pass `create_a2a_routes(..., task_store=...)` a shared A2A task store such as the SDK's `DatabaseTaskStore`; the default keeps A2A task records in memory. Whatever the store, the routes keep tasks per tenant: the store sees each request's user named after its tenant too, and the SDK's stores keep tasks per user, so a task id from one tenant finds nothing in another.

## Security

The A2A `tenant` is whatever the client sends: **authenticate callers in your app** (middleware, or `create_a2a_routes(..., context_builder=...)` to attach the authenticated user) and refuse requests for tenants they may not act for. Advertise your authentication scheme on the card (`AgentCard.security_schemes`) when clients need to know it.

::: opendatasci.api.a2a
