# Deploy on AWS

On AWS, an agent can keep everything in managed services: files in S3, records in DynamoDB, and its code in Bedrock AgentCore. Nothing stays on the server, so you can run as many copies as you need, for many [tenants](tenants.md).

```bash
pip install "open-data-sci[aws,a2a]"
```

| What | Class | Where |
|---|---|---|
| Workspace | `S3Workspace` | S3, in `<tenant>/<workspace>/` |
| Skills | `S3SkillStore` | S3, in `<tenant>/skills/` |
| MCP servers | `S3MCPServerStore` | S3, in `<tenant>/integrations/mcp.json`, and Secrets Manager |
| Memory of datasets | `DynamoDBContextStore` | DynamoDB |
| Background tasks | `DynamoDBBackgroundTaskDetailsStore` | DynamoDB, and results in S3 if you want |
| Conversations | `DynamoDBSaver`, from `langgraph-checkpoint-aws` | DynamoDB |
| Code execution | `AgentCoreSandboxFactory` | AgentCore Code Interpreter |

Each works on its own. Use those you need, with [others](own-backend.md) for the rest.

## 1. Create the resources

**Buckets.** One for workspaces, one for skills, one for settings, and one for the results of background tasks.

**Tables.** One for memory, one for tasks, and one for conversations. To try it out, create them with this. In production, use your infrastructure tool, with the same keys:

```python
from typing import Any

from opendatasci.context.aws import create_table as create_context_table
from opendatasci.tasks.aws import create_table as create_task_table


def create_tables(dynamodb: Any) -> None:
    create_context_table(dynamodb, "ods-context")  # keys: pk, sk
    create_task_table(dynamodb, "ods-tasks")  # keys: pk, sk
    dynamodb.create_table(
        TableName="ods-checkpoints",  # keys: PK, SK, in capitals
        KeySchema=[
            {"AttributeName": "PK", "KeyType": "HASH"},
            {"AttributeName": "SK", "KeyType": "RANGE"},
        ],
        AttributeDefinitions=[
            {"AttributeName": "PK", "AttributeType": "S"},
            {"AttributeName": "SK", "AttributeType": "S"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )
```

**A code interpreter.** Create a [custom one](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-create.html), with a network mode that reaches S3. AWS's default interpreter can't copy the workspace.

## 2. Set the permissions

| Role | What it may do |
|---|---|
| **The service's** | `sts:AssumeRole` on the tenants' roles |
| | `dynamodb:GetItem`, `PutItem`, `DeleteItem`, `Query`, `BatchGetItem` and `BatchWriteItem` on the three tables |
| | `s3:GetObject` and `s3:ListBucket` on the settings bucket, and `secretsmanager:GetSecretValue` on `opendatasci/*` |
| | `bedrock-agentcore:StartCodeInterpreterSession`, `InvokeCodeInterpreter` and `StopCodeInterpreterSession` |
| | Calling your Bedrock models |
| **Each tenant's** | `s3:ListBucket` for its prefix, and `s3:GetObject` and `s3:PutObject` on its files, in the workspace bucket |
| | `s3:ListBucket` for its prefix, and `s3:GetObject` on its files, in the skills bucket |
| | `s3:PutObject` in `tenant=<tenant>/` of the results bucket |
| **The interpreter's** | Nothing. Every tenant's code can reach this role |

A tenant's role must trust the service's role. The agent's code runs with the tenant's role, so give that role nothing the code shouldn't have.

## 3. Build the agent

```python
import boto3
from langgraph_checkpoint_aws import DynamoDBSaver

from opendatasci import Agent, OpenDataSciConfig
from opendatasci.aws_credentials import assume_role_session
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.aws import DynamoDBContextStore
from opendatasci.integrations.aws import S3MCPServerStore
from opendatasci.sandbox.aws import AgentCoreSandboxFactory
from opendatasci.skills.aws import S3SkillStore
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks import BackgroundTaskManager
from opendatasci.tasks.aws import DynamoDBBackgroundTaskDetailsStore
from opendatasci.workspace.aws import S3Workspace

REGION = "us-east-1"
config = OpenDataSciConfig(
    mode=OpenDataSciMode.CLOUD, provider="bedrock", aws_region=REGION
)

# With the service's role:
dynamodb = boto3.client("dynamodb", region_name=REGION)
settings_s3 = boto3.client("s3", region_name=REGION)
secrets = boto3.client("secretsmanager", region_name=REGION)
checkpointer = DynamoDBSaver(
    "ods-checkpoints", region_name=REGION, consistent_read=True
)


def build_agent(tenant: str, session_id: str) -> Agent:
    # With the tenant's role: its files, and the code the agent runs.
    aws = assume_role_session(
        f"arn:aws:iam::123456789012:role/ods-tenant-{tenant}",
        session_name=tenant,
        region_name=REGION,
    )
    s3 = aws.client("s3")
    workspace = S3Workspace(
        bucket="ods-data", tenant_id=tenant, workspace_id="default", client=s3
    )
    return Agent(
        workspace=workspace,
        session_id=session_id,
        tenant_id=tenant,
        context_store=DynamoDBContextStore(
            table_name="ods-context",
            tenant_id=tenant,
            workspace=workspace,
            client=dynamodb,
        ),
        skill_store=S3SkillStore(
            bucket="ods-skills",
            tenant_id=tenant,
            client=s3,
            fallback=DesktopSkillStore(),  # the built-in skills
            mode=OpenDataSciMode.CLOUD,
        ),
        background_task_manager=BackgroundTaskManager(
            DynamoDBBackgroundTaskDetailsStore(
                table_name="ods-tasks",
                tenant_id=tenant,
                session_id=session_id,
                client=dynamodb,
                outputs_bucket="ods-outputs",
                s3_client=s3,
            )
        ),
        sandbox_factory=AgentCoreSandboxFactory(
            region_name=REGION,
            code_interpreter_identifier="ods_interpreter-abc123",
            session=aws,
        ),
        mcp_server_store=S3MCPServerStore(
            bucket="ods-settings",
            tenant_id=tenant,
            client=settings_s3,
            secrets_client=secrets,
        ),
        checkpointer=checkpointer,
        config=config,
    )
```

`consistent_read=True` lets a copy of the service see what another has just saved.

In production, keep each tenant's session and clients between calls, as the [complete example](https://github.com/f4roukb/open-data-sci/blob/main/libs/open-data-sci/examples/api/041_fastapi_a2a_aws.py) does.

## 4. Serve it

`build_agent` is what [`create_a2a_routes`](a2a.md) takes, so you can serve it over A2A as it is. In an app of your own, open an agent for each request with `async with build_agent(tenant, session_id)`.

For several copies, also [share the A2A tasks](a2a.md#run-several-copies).

## How each part works

### Files and code

The sandbox copies the workspace from S3 before the first command, and saves new and changed files after each one. Keep what the agent doesn't need, such as raw archives, out of the workspace: all of it is copied.

Two agents can work on the same workspace. When one edits a file the other has just changed, it is told to read it again.

An agent whose workspace is in S3 has the [tools that aren't marked "Desktop"](../guides/tools.md#built-in-tools).

### Skills

Put a tenant's [skills](../guides/skills.md) in `<tenant>/skills/<name>/` of the bucket. With `fallback`, the agent has the built-in ones too. If two have the same name, the tenant's wins.

### MCP servers

A tenant's `<tenant>/integrations/mcp.json` lists its [MCP servers](../guides/mcp-servers.md). Name the secrets in it, and keep their values in Secrets Manager:

```json
{
  "mcpServers": {
    "github": {
      "url": "https://api.githubcopilot.com/mcp/",
      "headers": {"Authorization": {"secret": "github"}}
    }
  }
}
```

Here, the header's whole value, such as `Bearer ghp_...`, is in the secret `opendatasci/<tenant>/github`. A tenant can name only its own secrets.

The file is read at every turn, so changes apply from the next one. Only servers with a `url` are used: a tenant can't start programs on your service.

### Background tasks

Tasks run in the process of the agent that started them. Their records are in DynamoDB, so any other process can show how they are doing:

```python
from typing import Any

from opendatasci.tasks.aws import DynamoDBBackgroundTaskDetailsStore


async def progress(dynamodb: Any, tenant: str, session_id: str) -> list[str]:
    store = DynamoDBBackgroundTaskDetailsStore(
        table_name="ods-tasks",
        tenant_id=tenant,
        session_id=session_id,
        client=dynamodb,
    )
    tasks = await store.list_tasks()
    return [f"{task.summary}: {task.status}" for task in tasks]
```

With `outputs_bucket`, each result is also a Markdown file, in `tenant=<tenant>/year=.../month=.../day=.../`.

### Conversations

`DynamoDBSaver` can delete old conversations by itself: pass `ttl_seconds`, and turn on TTL for the table's `ttl` attribute. To move large ones to S3, pass `s3_offload_config={"bucket_name": "..."}`.

## Reference

::: opendatasci.workspace.aws.S3Workspace
    options:
      members: false

::: opendatasci.skills.aws.S3SkillStore
    options:
      members: false

::: opendatasci.integrations.aws.S3MCPServerStore
    options:
      members: false

::: opendatasci.context.aws.DynamoDBContextStore
    options:
      members: false

::: opendatasci.context.aws.create_table

::: opendatasci.tasks.aws.DynamoDBBackgroundTaskDetailsStore
    options:
      members: false

`opendatasci.tasks.aws.create_table` is the same function, for the table of tasks.

::: opendatasci.sandbox.aws.AgentCoreSandboxFactory
    options:
      members: false

::: opendatasci.sandbox.aws.AgentCoreSandbox
    options:
      members:
        - start
        - close
