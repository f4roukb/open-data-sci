# Deploying on AWS

OpenDataSci ships AWS implementations of its storage and execution interfaces, so an agent can run as a **stateless, multi-tenant service**: every piece of state lives in S3 or DynamoDB, partitioned by tenant, and any replica can serve any request. Install the `aws` extra:

```bash
pip install "open-data-sci[aws]"
```

It includes Bedrock; another LLM provider needs [its own extra](../get-started/installation.md#extras).

Each implementation is independent — use one, several, or mix them with desktop or custom backends. None is configured through `OpenDataSciConfig`: you construct them and pass them to `Agent`. Each takes a `tenant_id` that leads every S3 key and DynamoDB partition key, and an optional boto3 `client` (one is created from the default credentials otherwise).

| Interface | AWS implementation | Storage |
|---|---|---|
| `BaseWorkspace` | `opendatasci.workspace.aws.S3Workspace` | `s3://<bucket>/<tenant_id>/<workspace_id>/` |
| `BaseSkillStore` | `opendatasci.skills.aws.S3SkillStore` | `s3://<bucket>/<tenant_id>/skills/<name>/SKILL.md` |
| `BaseContextStore` | `opendatasci.context.aws.DynamoDBContextStore` | DynamoDB table |
| `BaseBackgroundTaskDetailsStore` | `opendatasci.tasks.aws.DynamoDBBackgroundTaskDetailsStore`, given to `BackgroundTaskManager` | DynamoDB table |
| `BaseMCPServerStore` | `opendatasci.integrations.aws.S3MCPServerStore` | `s3://<bucket>/<tenant_id>/integrations/mcp.json` + Secrets Manager |
| `BaseStatelessSandboxFactory` | `opendatasci.sandbox.aws.AgentCoreSandboxFactory` | Bedrock AgentCore Code Interpreter |
| `BaseCheckpointSaver` | `langgraph_checkpoint_aws.DynamoDBSaver` (third-party) | DynamoDB table (+ optional S3) |

## Wiring an agent for one tenant

```python
import boto3
from langgraph_checkpoint_aws import DynamoDBSaver

from opendatasci import Agent
from opendatasci.aws_credentials import assume_role_session
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.aws import DynamoDBContextStore
from opendatasci.integrations.aws import S3MCPServerStore
from opendatasci.sandbox.aws import AgentCoreSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.skills.aws import S3SkillStore
from opendatasci.tasks import BackgroundTaskManager
from opendatasci.tasks.aws import DynamoDBBackgroundTaskDetailsStore
from opendatasci.workspace.aws import S3Workspace

ddb = boto3.client("dynamodb")  # the service's own tables
checkpointer = DynamoDBSaver(table_name="ods-checkpoints", consistent_read=True)  # shared


def build_agent(tenant_id: str, session_id: str) -> Agent:
    # The tenant's data is reached as the tenant's role (see "Tenant permissions").
    tenant = assume_role_session(
        f"arn:aws:iam::123456789012:role/ods-tenant-{tenant_id}", tenant_id
    )
    s3 = tenant.client("s3")
    workspace = S3Workspace(
        bucket="ods-data", tenant_id=tenant_id, workspace_id="default", client=s3
    )
    return Agent(
        workspace=workspace,
        session_id=session_id,
        tenant_id=tenant_id,
        context_store=DynamoDBContextStore(
            table_name="ods-context", tenant_id=tenant_id, workspace=workspace, client=ddb
        ),
        skill_store=S3SkillStore(
            bucket="ods-skills",
            tenant_id=tenant_id,
            client=s3,
            fallback=DesktopSkillStore(),
            mode=OpenDataSciMode.CLOUD,  # hides desktop-only skills, the fallback's included
        ),
        sandbox_factory=AgentCoreSandboxFactory(
            code_interpreter_identifier="ods_interpreter-abc123",  # custom interpreter, see below
            session=tenant,
        ),
        background_task_manager=BackgroundTaskManager(
            DynamoDBBackgroundTaskDetailsStore(
                table_name="ods-tasks",
                tenant_id=tenant_id,
                session_id=session_id,
                client=ddb,
                outputs_bucket="ods-outputs",
                s3_client=s3,  # optional
            )
        ),
        checkpointer=checkpointer,
        mcp_server_store=S3MCPServerStore(
            bucket="ods-config",
            tenant_id=tenant_id,
            client=s3,
            secrets_client=tenant.client("secretsmanager"),
        ),
    )
```

`build_agent` fits [`create_a2a_routes`](a2a.md) directly: the A2A `tenant` and `contextId` become `tenant_id` and `session_id`.

In a real service, cache each tenant's session and clients rather than building them per request, as the example below does.

Keep skills and workspaces in separate buckets (or give workspaces an id other than `skills`): both live under `<tenant_id>/`.

[`examples/api/041_fastapi_a2a_aws.py`](https://github.com/f4roukb/open-data-sci/blob/main/libs/open-data-sci/examples/api/041_fastapi_a2a_aws.py) is this wiring as a runnable FastAPI service.

## Tenant permissions

The agent runs code the model wrote, so the prefixes in the code above only keep honest code apart: isolation comes from credentials. Each tenant (a user, a group...) gets an IAM role allowing what it may reach, and the service builds what touches that tenant's data from `assume_role_session(role_arn, session_name)`, a boto3 session whose credentials renew themselves. How a tenant maps to a role is up to the service: one role per tenant, or one shared role given session `tags` that its policies match on (`aws:PrincipalTag`).

- The tenant's role: its own S3 prefixes (and secrets), plus whatever else it may use. Its trust policy lets the service's role assume it.
- The service's role: `sts:AssumeRole` on the tenants' roles, its own tables, and the AgentCore and Bedrock calls.
- The code interpreter's execution role: **nothing**, since any code in a session can reach it.

The sandbox's sync and every execution run with the tenant's credentials, renewed before each call. The service's own tables (context, tasks, checkpoints) stay on the service's credentials.

## Tables

Every OpenDataSci table has a string partition key `pk` and a string sort key `sk`. Each module has a `create_table(client, table_name)` helper for development and tests; in production create them with your infrastructure-as-code tool. Use one table per component.

```python
from opendatasci.context.aws import create_table as create_context_table
from opendatasci.tasks.aws import create_table as create_task_table

create_context_table(ddb, "ods-context")
create_task_table(ddb, "ods-tasks")
```

## Components

### Workspace — `S3Workspace`

A file's version is its ETag, and `write_file` uses S3 conditional writes (`If-None-Match` for new files, `If-Match` for updates), so two agents editing the same file cannot both succeed: the loser gets a `WorkspaceConflictError`, as with `DesktopWorkspace`. `get_version` on a directory hashes the ETags of every file under it. Paths must be relative; `.opendatasci/` is refused.

### Skills — `S3SkillStore`

Reads Agent Skills folders (`<name>/SKILL.md` plus any files) from S3. Pass `fallback=DesktopSkillStore()` to keep the built-in skills available in cloud mode (`data-science`, `machine-learning` and `quantitative-analysis`); a skill in S3 wins over a fallback skill of the same name.

### Dataset knowledge — `DynamoDBContextStore`

Stores the same [OKF](https://github.com/open-knowledge-format/open-knowledge-format) documents `DesktopContextStore` writes — dataset notes and profile cards. Datasets are keyed by `workspace.get_version(path)`, so knowledge follows a dataset's content. Items: `pk = "<tenant_id>#dataset#<hash>"` with `sk = "notes" | "profile"`. A DynamoDB item is limited to 400 KB, which bounds one dataset's notes or profile.

### Background tasks — `DynamoDBBackgroundTaskDetailsStore`

Background work (workers, long-running tools) still runs as asyncio tasks in the agent's process, and the agent is notified of updates in-process as before; updates wait to be pulled in the `updates_inbox` given to the `BackgroundTaskManager`, in memory by default (there's no DynamoDB inbox yet). What its `DynamoDBBackgroundTaskDetailsStore` moves to DynamoDB is the durable state — task records with their activity log, updates, and monitors — so another process, such as an API endpoint reporting progress, can read it with `get_task` / `list_tasks`. Items share `pk = "<tenant_id>#<session_id>"`, with `sk = "task#…"`, `"update#<time>#…"` and `"monitor#…"`. With `outputs_bucket`, each finished task's output is written to `s3://<bucket>/tenant=<tenant_id>/year=…/month=…/day=…/<task_id>.md`.

Limits: `cancel_task` only stops tasks running in the calling process; activity is trimmed to keep a record under DynamoDB's 400 KB item limit, but a very large task result (over about 140 KB) fails to save; old items are not expired.

### MCP servers — `S3MCPServerStore`

Each tenant's MCP servers, in the desktop's `mcp.json` format at `s3://<bucket>/<tenant_id>/integrations/mcp.json`, read at the start of every turn. Credentials stay out of the file: a header given as `{"secret": "<name>"}` takes the value of the Secrets Manager secret `opendatasci/<tenant_id>/<name>` (`secret_prefix` changes `opendatasci/`). A name cannot contain `/`, so a tenant's file can only use its own tenant's secrets.

```json
{"mcpServers": {"github": {
    "url": "https://api.githubcopilot.com/mcp/",
    "headers": {"Authorization": {"secret": "github"}}
}}}
```

Servers run by a `command` are left out, so a tenant can't run programs on the service. As on the desktop, `available_to` (`agent`, the default, `workers` or `all`) says who gets a server's tools, and `modes` lists the agentic modes they are offered in (every one by default). A server whose secret cannot be read is left out, and a missing or malformed file lists none; both are logged. The service needs `s3:GetObject` on the file and `secretsmanager:GetSecretValue` on `arn:aws:secretsmanager:<region>:<account>:secret:opendatasci/*`. An `Agent` without a `mcp_server_store` uses no MCP servers: `OpenDataSciConfig.mcp_servers` is read only by `create_desktop_agent()`. For another backend, implement `BaseMCPServerStore.list_servers()`.

### Code execution — `AgentCoreSandboxFactory`

Runs the agent's shell commands, Python included, in an [Amazon Bedrock AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html) session (one per agent), returning the same results as the desktop sandbox. It runs as the tenant's role when given the tenant's `session` (see [Tenant permissions](#tenant-permissions)), so build one factory per tenant. For an `S3Workspace` (`s3://` reference), the session downloads the workspace prefix before the first execution and uploads new and changed files after each one (never `.opendatasci/`). A desktop workspace is refused, since the session can't see the desktop's files.

Requirements and limits:

- S3 sync needs a **custom code interpreter** (not `aws.codeinterpreter.v1`) with network access to S3. The tenant's role needs `s3:ListBucket` on the bucket for its prefix and `s3:GetObject` / `s3:PutObject` on `arn:aws:s3:::<bucket>/<prefix>/*`. The service calling it needs `bedrock-agentcore:StartCodeInterpreterSession`, `InvokeCodeInterpreter` and `StopCodeInterpreterSession`.
- The whole prefix is downloaded on first use — not suited to very large datasets. Deleted files are not removed from S3.
- One code snippet is limited to about 96 KB, and printed output arrives when the execution ends rather than line by line.
- The session's network is the code interpreter's own network mode: the agent can't ask the user for more domains (`execute` has no `network_domains` here), nor show the user a server (`serve_port`). The agent and its workers have no `web_search` or `fetch_url`: the web tools are for local workspaces only.

### Checkpoints — `DynamoDBSaver`

Conversation state is checkpointed by LangGraph; `langgraph-checkpoint-aws` (included in the `aws` extra) provides a DynamoDB saver. It does not create its table: create one with **upper-case** string keys `PK` (partition) and `SK` (sort), and enable TTL on the `ttl` attribute if you pass `ttl_seconds`. Pass `consistent_read=True` so a replica sees a checkpoint another just wrote, and `s3_offload_config={"bucket_name": ...}` for checkpoints over 350 KB.

The checkpointer holds the whole conversation, the session's plan included. An agent's thread id is its tenant and session, `["<tenant_id>", "<session_id>"]` as JSON, so one tenant's agent can never read another's checkpoints, whatever session id it is given. Clearing the conversation (`clear_chat_history`) deletes the thread, which needs `dynamodb:DeleteItem` in addition to the read/write permissions in the package's README.

## Every dependency and its implementations

OpenDataSci runs both on the desktop and in the AWS cloud. Every stateful dependency it relies on — where it stores data, where it runs code, where it keeps memory — sits behind an abstract interface, and each ships with a desktop implementation and, where it applies, an AWS one. Support for other cloud providers, technologies and stacks can be added the same way: implement the interface and the agent keeps working unchanged.

| Dependency | Utility | Abstraction | Desktop (shipped) | AWS (shipped) | Other open-source option | Other cloud option |
|---|---|---|---|---|---|---|
| Workspace | The dataset files and other workspace artifacts | `BaseWorkspace` | Directory on disk | `S3Workspace` (S3) | Object store (e.g., Ceph, MinIO) | GCS or Azure Blob Storage |
| Code execution | Running the agent's sandboxed shell commands, Python included | `BaseStatelessSandbox` | OS sandbox | `AgentCoreSandboxFactory` (Bedrock AgentCore) | gVisor | Fargate |
| Notebooks | The notebooks the agent writes and runs in notebook mode, each with its own kernel | `BaseNotebookManager` | `.ipynb` files in the workspace, run in an IPython sandbox | | | |
| Python environment | The interpreter and packages the agent's code runs with | `BasePythonEnv` | `uv` virtual environment | Provided by the sandbox | Conda | Container image |
| Project memory | Dataset profiles and notes | `BaseContextStore` | The workspace's `.opendatasci/` directory | `DynamoDBContextStore` (DynamoDB) | MongoDB | MongoDB Atlas |
| Conversation checkpoints | Conversation state, keyed by tenant and session, the plan and pending questions and approvals included | `BaseCheckpointSaver` (LangGraph) | SQLite file in the session's temp folder | `DynamoDBSaver` (third-party, DynamoDB) | MongoDB | MongoDB Atlas |
| Background tasks | Running and tracking background tasks | `BaseBackgroundTaskManager` | `BackgroundTaskManager` (in-process async tasks) | `BackgroundTaskManager` (in-process async tasks) | Celery + Valkey | Celery + SQS |
| Background task details | The tasks' records, activity, monitors and updates | `BaseBackgroundTaskDetailsStore` | `DesktopBackgroundTaskDetailsStore` (in memory) | `DynamoDBBackgroundTaskDetailsStore` (DynamoDB) | | |
| Skill store | Skill folders shared across an agent fleet | `BaseSkillStore` | Skill folders on disk | `S3SkillStore` (S3) | Object store (e.g., Ceph, MinIO) | GCS or Azure Blob Storage |
| MCP servers | The MCP servers whose tools the agent discovers every turn | `BaseMCPServerStore` | `StaticMCPServerStore` (config) | `S3MCPServerStore` (S3) | | |
| Computer use | Opening the workspace's files in the user's apps and taking screenshots | `BaseComputerUseManager` | `LinuxComputerUseManager` (freedesktop, xdg-desktop-portal), `MacOSComputerUseManager` | | | |
| Agent messaging | Agents and workers in a workspace finding and messaging each other | `BaseCrossSessionCommunicationManager` | Files in the temp directory | | Valkey | SQS |
| Human approval channel | Collecting the user's approve/reject decision for guarded actions (`ask_for_command_approval`, `ask_for_approval`) | `BaseHumanApprovalManager` | `HumanApprovalManager` (pauses the agent until the user answers) | A2A `input-required` (`opendatasci.api.a2a`) | | |

The desktop implementations are the defaults; the AWS ones make a stateless, multi-tenant service. Each implementation is independent, so a deployment can mix them per dependency. The last two columns are routes to other providers and stacks; where it fits, the same technology carries across rows instead of pulling in something new per dependency: MongoDB covers both project memory and checkpoints, Valkey covers both the task queue and agent messaging, and the same object store covers both workspace and skill registry.
