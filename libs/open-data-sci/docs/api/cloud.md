# Deploying on AWS

OpenDataSci ships AWS implementations of its storage and execution interfaces, so an agent can run as a **stateless, multi-tenant service**: every piece of state lives in S3 or DynamoDB, partitioned by tenant, and any replica can serve any request. Install the `aws` extra:

```bash
pip install "open-data-sci[aws]"
```

Each implementation is independent — use one, several, or mix them with desktop or custom backends. None is configured through `OpenDataSciConfig`: you construct them and pass them to `Agent`. Each takes a `tenant_id` that leads every S3 key and DynamoDB partition key, and an optional boto3 `client` (one is created from the default credentials otherwise).

| Interface | AWS implementation | Storage |
|---|---|---|
| `BaseWorkspace` | `opendatasci.workspace.s3.S3Workspace` | `s3://<bucket>/<tenant_id>/<workspace_id>/` |
| `BaseSkillStore` | `opendatasci.skills.s3_store.S3SkillStore` | `s3://<bucket>/<tenant_id>/skills/<name>/SKILL.md` |
| `BaseSessionManager` | `opendatasci.session.aws_session_manager.DynamoDBSessionManager` | DynamoDB table |
| `BaseContextStore` | `opendatasci.context.dynamodb.DynamoDBContextStore` | DynamoDB table |
| `BackgroundTaskManagerBase` | `opendatasci.tasks.aws_task_manager.DynamoDBBackgroundTaskManager` | DynamoDB table |
| `BaseSandboxFactory` | `opendatasci.sandbox.agentcore.AgentCoreSandboxFactory` | Bedrock AgentCore Code Interpreter |
| `BaseCheckpointSaver` | `langgraph_checkpoint_aws.DynamoDBSaver` (third-party) | DynamoDB table (+ optional S3) |

## Wiring an agent for one tenant

```python
import boto3
from langgraph_checkpoint_aws import DynamoDBSaver

from opendatasci import Agent
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.dynamodb import DynamoDBContextStore
from opendatasci.sandbox.agentcore import AgentCoreSandboxFactory
from opendatasci.session.aws_session_manager import DynamoDBSessionManager
from opendatasci.skills.desktop_store import DesktopSkillStore
from opendatasci.skills.s3_store import S3SkillStore
from opendatasci.tasks.aws_task_manager import DynamoDBBackgroundTaskManager
from opendatasci.workspace.s3 import S3Workspace

s3 = boto3.client("s3")
ddb = boto3.client("dynamodb")
checkpointer = DynamoDBSaver(table_name="ods-checkpoints", consistent_read=True)  # shared
# Shared too: each sandbox syncs the workspace the agent passes to create().
sandbox_factory = AgentCoreSandboxFactory(
    code_interpreter_identifier="ods_interpreter-abc123"  # custom interpreter, see below
)


def build_agent(tenant_id: str, session_id: str) -> Agent:
    workspace = S3Workspace(bucket="ods-data", tenant_id=tenant_id, workspace_id="default", client=s3)
    return Agent(
        workspace=workspace,
        session_id=session_id,
        session_manager=DynamoDBSessionManager(
            table_name="ods-sessions", tenant_id=tenant_id, session_id=session_id, client=ddb
        ),
        context_store=DynamoDBContextStore(
            table_name="ods-context", tenant_id=tenant_id, workspace=workspace, client=ddb
        ),
        skill_store=S3SkillStore(
            bucket="ods-skills", tenant_id=tenant_id, client=s3, fallback=DesktopSkillStore(),
            mode=OpenDataSciMode.CLOUD,  # hides desktop-only skills, the fallback's included
        ),
        sandbox_factory=sandbox_factory,
        background_task_manager=DynamoDBBackgroundTaskManager(
            table_name="ods-tasks", tenant_id=tenant_id, session_id=session_id, client=ddb,
            outputs_bucket="ods-outputs", s3_client=s3,  # optional
        ),
        checkpointer=checkpointer,
    )
```

`build_agent` fits [`create_a2a_routes`](a2a.md) directly: the A2A `tenant` and `contextId` become `tenant_id` and `session_id`.

Keep skills and workspaces in separate buckets (or give workspaces an id other than `skills`): both live under `<tenant_id>/`.

## Tables

Every OpenDataSci table has a string partition key `pk` and a string sort key `sk`. Each module has a `create_table(client, table_name)` helper for development and tests; in production create them with your infrastructure-as-code tool. Use one table per component.

```python
from opendatasci.context.dynamodb import create_table as create_context_table
from opendatasci.session.aws_session_manager import create_table as create_session_table

from opendatasci.tasks.aws_task_manager import create_table as create_task_table

create_session_table(ddb, "ods-sessions")
create_context_table(ddb, "ods-context")
create_task_table(ddb, "ods-tasks")
```

## Components

### Workspace — `S3Workspace`

A file's version is its ETag, and `write_file` uses S3 conditional writes (`If-None-Match` for new files, `If-Match` for updates), so two agents editing the same file cannot both succeed: the loser gets a `WorkspaceConflictError`, as with `DesktopWorkspace`. `get_version` on a directory hashes the ETags of every file under it. Paths must be relative; `.opendatasci/` is refused.

### Skills — `S3SkillStore`

Reads Agent Skills folders (`<name>/SKILL.md` plus any files) from S3. Pass `fallback=DesktopSkillStore()` to keep the built-in skills; a skill in S3 wins over a fallback skill of the same name.

### Sessions — `DynamoDBSessionManager`

Maps a session to its conversation threads. Item: `pk = "<tenant_id>#<session_id>"`, `sk = "<created_at>#<thread_id>"`; the newest thread is current.

### Dataset knowledge and plans — `DynamoDBContextStore`

Stores the same [OKF](https://github.com/open-knowledge-format/open-knowledge-format) documents `DesktopContextStore` writes — dataset notes and profile cards — plus the session's plan. Datasets are keyed by `workspace.get_version(path)`, so knowledge follows a dataset's content. Items: `pk = "<tenant_id>#dataset#<hash>"` with `sk = "notes" | "profile"`, and `pk = "<tenant_id>#plan#<session_id>"`. A DynamoDB item is limited to 400 KB, which bounds one dataset's notes or profile.

### Background tasks — `DynamoDBBackgroundTaskManager`

Background work (workers, long-running tools) still runs as asyncio tasks in the agent's process, and the agent is notified of updates in-process as before. What moves to DynamoDB is the durable state — task records with their activity log, updates, and monitors — so another process, such as an API endpoint reporting progress, can read it with `get_task` / `list_tasks`. Items share `pk = "<tenant_id>#<session_id>"`, with `sk = "task#…"`, `"update#<time>#…"` and `"monitor#…"`. With `outputs_bucket`, each finished task's output is written to `s3://<bucket>/tenant=<tenant_id>/year=…/month=…/day=…/<task_id>.md`.

Limits: `cancel_task` only stops tasks running in the calling process; activity is trimmed to keep a record under DynamoDB's 400 KB item limit, but a very large task result (over about 140 KB) fails to save; old items are not expired.

### Code execution — `AgentCoreSandboxFactory`

Runs the agent's Python and allow-listed CLI commands in an [Amazon Bedrock AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html) session (one per agent), returning the same results as the desktop sandbox. The agent passes its workspace to the factory when it creates its sandbox, so one factory serves every tenant: for an `S3Workspace` (`s3://` reference), the session downloads the workspace prefix before the first execution and uploads new and changed files after each one (never `.opendatasci/`). A desktop workspace is refused, since the session can't see the desktop's files.

Requirements and limits:

- S3 sync needs a **custom code interpreter** (not `aws.codeinterpreter.v1`) whose execution role allows `s3:ListBucket` on the bucket for the prefix and `s3:GetObject` / `s3:PutObject` on `arn:aws:s3:::<bucket>/<prefix>/*`, with network access to S3. The service calling it needs `bedrock-agentcore:StartCodeInterpreterSession`, `InvokeCodeInterpreter` and `StopCodeInterpreterSession`.
- The whole prefix is downloaded on first use — not suited to very large datasets. Deleted files are not removed from S3.
- One code snippet is limited to about 96 KB, and printed output arrives when the execution ends rather than line by line.

### Checkpoints — `DynamoDBSaver`

Conversation state is checkpointed by LangGraph; `langgraph-checkpoint-aws` (included in the `aws` extra) provides a DynamoDB saver. It does not create its table: create one with **upper-case** string keys `PK` (partition) and `SK` (sort), and enable TTL on the `ttl` attribute if you pass `ttl_seconds`. Pass `consistent_read=True` so a replica sees a checkpoint another just wrote, and `s3_offload_config={"bucket_name": ...}` for checkpoints over 350 KB.

The saver's keys hold the thread id but no tenant. Tenants stay apart because thread ids are random UUIDs handed out by the tenant-partitioned session manager — never accept a thread id from a client. Deleting threads needs `dynamodb:DeleteItem` in addition to the read/write permissions in the package's README.
