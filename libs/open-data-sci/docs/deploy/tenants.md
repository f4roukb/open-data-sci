# Keep tenants apart

A **tenant** is whoever you keep separate from the others: a customer, a team or a user. When you serve several, each must reach only its own data.

The model writes and runs code, so telling it to stay in one folder is not enough. Three things keep tenants apart:

1. **You know who is calling.** [Authenticate the caller](a2a.md#authenticate-your-callers), and take the tenant from its credentials.
2. **Each tenant has its own agents,** built with its `tenant_id` and its own stores.
3. **The agent's code has only that tenant's permissions.**

## Give each tenant its own agents

Build an agent per tenant and conversation, never one for several tenants:

```python
import re
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from opendatasci import Agent, DesktopWorkspace, OpenDataSciConfig
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.sandbox.desktop import DesktopSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks import BackgroundTaskManager
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore

config = OpenDataSciConfig(mode=OpenDataSciMode.CLOUD)
checkpointer = MemorySaver()  # shared: it keeps tenants apart itself

# This machine's: a configuration in cloud mode has none.
operating_system = OpenDataSciConfig(
    mode=OpenDataSciMode.DESKTOP
).operating_system
sandbox_factory = DesktopSandboxFactory(
    python_env=create_desktop_python_env(
        deep_learning=False, operating_system=operating_system
    ),
    operating_system=operating_system,
)


def build_agent(tenant: str, session_id: str) -> Agent:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tenant):
        raise ValueError("Invalid tenant.")
    folder = Path("workspaces") / tenant
    folder.mkdir(parents=True, exist_ok=True)
    return Agent(
        workspace=DesktopWorkspace(folder),
        session_id=session_id,
        tenant_id=tenant,
        context_store=DesktopContextStore(folder),
        skill_store=DesktopSkillStore(mode=OpenDataSciMode.CLOUD),
        background_task_manager=BackgroundTaskManager(
            DesktopBackgroundTaskDetailsStore()
        ),
        sandbox_factory=sandbox_factory,
        checkpointer=checkpointer,
        config=config,
    )
```

- **`tenant_id`** separates conversations. Two tenants with the same `session_id` have two conversations.
- **Check a name before you use it in a path,** as here.
- **`OpenDataSciMode.CLOUD`** leaves out the [skills made for the desktop](../guides/skills.md#built-in-skills).
- **The Python environment** is shared, and must be [built once](../guides/python-environment.md#build-it). Only the sandbox gets it, not the `Agent`, so no tenant can install packages in it.

!!! warning "All these agents share one machine"
    The desktop sandbox lets code read most files of the machine, including other tenants' folders: see [Sandbox limits](../guides/sandbox-limits.md). Use it for people who may see each other's data. Otherwise, run the code [somewhere else](../guides/sandbox.md#run-code-somewhere-else), such as [on AWS](aws.md).

## Limit what the code can reach

Run each tenant's code where only its data can be reached, with credentials that open nothing else. On AWS, that is an IAM role per tenant.

`assume_role_session` gives you a boto3 session that acts as a role. Its credentials renew themselves:

```python
import boto3

from opendatasci.aws_credentials import assume_role_session


def tenant_session(tenant: str) -> boto3.Session:
    role = f"arn:aws:iam::123456789012:role/ods-tenant-{tenant}"
    return assume_role_session(role, session_name=tenant)
```

Give it to the tenant's sandbox and S3 stores, as in [Deploy on AWS](aws.md#3-build-the-agent).

For many tenants, one shared role can do. Pass `tags={"tenant": tenant}`, and match them in the role's policies with `aws:PrincipalTag/tenant`. The role's trust policy must allow `sts:TagSession`.

!!! warning "The agent's code can use every permission of the role"
    Leave out what it has no business with, such as secrets.

## Reference

::: opendatasci.aws_credentials.assume_role_session
