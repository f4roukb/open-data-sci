"""040 — Serve OpenDataSci over A2A from a FastAPI app (runs on your machine).

`create_a2a_routes` returns plain Starlette routes, so the A2A endpoints mount
into an app you own. This example adds:

* one workspace directory per tenant under ./workspaces/,
* the Python environment the agents' code runs in, built the first time the app
  starts, which downloads the data science libraries,
* a /healthz route next to the A2A routes.

Prerequisites:
    pip install "open-data-sci[a2a,anthropic]" fastapi uvicorn
    # and the sandbox's system packages: see docs/get-started/installation.md
    export ANTHROPIC_API_KEY=sk-ant-...

Run:
    uvicorn 040_fastapi_a2a_local:app --port 8080

Talk to it with 042_a2a_client.py, or fetch the Agent Card:
    curl localhost:8080/.well-known/agent-card.json

For an AWS deployment with no local state, see 041_fastapi_a2a_aws.py.
"""

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from langgraph.checkpoint.memory import MemorySaver

from opendatasci import Agent, OpenDataSciConfig
from opendatasci.api.a2a import agent_card, create_a2a_routes
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.sandbox.desktop import DesktopSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks import BackgroundTaskManager
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.workspace.desktop import DesktopWorkspace

RPC_URL = "/a2a"
WORKSPACES = Path("workspaces")

config = OpenDataSciConfig(mode=OpenDataSciMode.CLOUD, provider="anthropic")

# The agent is rebuilt for every request, so state that must outlive a request
# lives outside it. The checkpointer holds a conversation paused on a question
# or an approval; an in-memory one serves a single process. With several
# replicas use a shared one (see 041_fastapi_a2a_aws.py).
checkpointer = MemorySaver()
# operating_system is None in cloud mode, and this sandbox needs the server's: ask in desktop mode.
operating_system = OpenDataSciConfig(mode=OpenDataSciMode.DESKTOP).operating_system
# Only the sandbox gets the environment, not the agent, which could otherwise
# install packages that the other tenants' code would run.
python_env = create_desktop_python_env(deep_learning=False, operating_system=operating_system)
sandbox_factory = DesktopSandboxFactory(python_env=python_env, operating_system=operating_system)
# Served to others: no desktop-only skills.
skill_store = DesktopSkillStore(mode=OpenDataSciMode.CLOUD)


def build_agent(tenant: str, context_id: str) -> Agent:
    """Build the agent for one request: A2A ``tenant`` picks the data, ``contextId`` the session."""
    # The tenant comes from the request: never build a path from it unchecked.
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tenant):
        raise ValueError(f"invalid tenant {tenant!r}")
    workspace_dir = WORKSPACES / tenant
    workspace_dir.mkdir(parents=True, exist_ok=True)
    return Agent(
        workspace=DesktopWorkspace(workspace_dir),
        session_id=context_id,
        tenant_id=tenant,
        context_store=DesktopContextStore(workspace_dir),
        skill_store=skill_store,
        background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
        sandbox_factory=sandbox_factory,
        checkpointer=checkpointer,
        config=config,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await python_env.ensure(on_output=print)
    yield


app = FastAPI(title="OpenDataSci A2A", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# The Agent Card advertises where clients send requests; use your public URL.
card = agent_card(url=f"http://localhost:8080{RPC_URL}")
app.router.routes.extend(create_a2a_routes(build_agent, card, rpc_url=RPC_URL))
