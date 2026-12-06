"""041 — A stateless, multi-tenant OpenDataSci service on AWS.

The same FastAPI + A2A app as 040_fastapi_a2a_local.py, but every piece of
state lives in AWS and is partitioned by tenant, so any replica can serve any
request and nothing is written to local disk:

    workspace        S3             S3Workspace
    skills           S3             S3SkillStore (+ the built-in skills)
    sessions         DynamoDB       DynamoDBSessionManager
    dataset context  DynamoDB       DynamoDBContextStore
    background tasks DynamoDB (+S3) DynamoDBBackgroundTaskManager
    checkpoints      DynamoDB       DynamoDBSaver
    code execution   AgentCore      AgentCoreSandboxFactory
    MCP servers      S3 (+secrets)  S3MCPServerStore
    A2A task records Aurora/RDS     the A2A SDK's DatabaseTaskStore (see below)
    LLM              Bedrock        provider="bedrock"

Prerequisites:
    pip install "open-data-sci[aws,a2a]" fastapi uvicorn

    Create the tables and buckets first (see docs/api/cloud.md) and set:
        ODS_DATA_BUCKET, ODS_SKILLS_BUCKET, ODS_OUTPUTS_BUCKET, ODS_CONFIG_BUCKET
        ODS_SESSIONS_TABLE, ODS_CONTEXT_TABLE, ODS_TASKS_TABLE, ODS_CHECKPOINTS_TABLE
        ODS_INTERPRETER_ID      (custom AgentCore code interpreter, whose role allows nothing)
        ODS_TENANT_ROLE_ARN     (e.g. arn:aws:iam::123456789012:role/ods-tenant-{tenant})
        ODS_PUBLIC_URL          (where clients reach this service)

    The service's credentials come from the usual boto3 chain (an IAM role in
    ECS/Lambda). Each tenant's data is reached with that tenant's own role, so
    model-written code in the sandbox can only reach what the tenant may.

Run:
    uvicorn 041_fastapi_a2a_aws:app --port 8080
"""

import functools
import os
from types import SimpleNamespace

import boto3
from fastapi import FastAPI
from langgraph_checkpoint_aws import DynamoDBSaver

from opendatasci import Agent, OpenDataSciConfig
from opendatasci.api.a2a import agent_card, create_a2a_routes
from opendatasci.aws_credentials import assume_role_session
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.aws_context_store import DynamoDBContextStore
from opendatasci.integrations.aws_mcp_server_store import S3MCPServerStore
from opendatasci.sandbox.aws_sandbox import AgentCoreSandboxFactory
from opendatasci.session.aws_session_manager import DynamoDBSessionManager
from opendatasci.skills.aws_skill_store import S3SkillStore
from opendatasci.skills.desktop_store import DesktopSkillStore
from opendatasci.tasks.aws_task_manager import DynamoDBBackgroundTaskManager
from opendatasci.workspace.aws_workspace import S3Workspace

RPC_URL = "/a2a"

# ── Shared, process-wide clients and stores ───────────────────────────────────

# The service's own tables (sessions, context, tasks, checkpoints).
ddb = boto3.client("dynamodb")

config = OpenDataSciConfig(
    provider="bedrock",
    model="us.anthropic.claude-sonnet-5-5",
    secondary_provider="bedrock",
    secondary_model="us.anthropic.claude-haiku-5-5",
)

# Checkpoints hold a conversation paused on a question or approval, so a reply
# can land on a different replica. `consistent_read` lets that replica see it.
checkpointer = DynamoDBSaver(table_name=os.environ["ODS_CHECKPOINTS_TABLE"], consistent_read=True)


@functools.lru_cache(maxsize=1024)
def tenant_aws(tenant: str) -> SimpleNamespace:
    """What reaches one tenant's data, acting as the tenant's role (credentials renew themselves)."""
    session = assume_role_session(os.environ["ODS_TENANT_ROLE_ARN"].format(tenant=tenant), tenant)
    return SimpleNamespace(
        s3=session.client("s3"),
        secrets=session.client("secretsmanager"),
        sandbox_factory=AgentCoreSandboxFactory(
            code_interpreter_identifier=os.environ["ODS_INTERPRETER_ID"], session=session
        ),
    )


def build_agent(tenant: str, context_id: str) -> Agent:
    """Build the agent for one request: A2A ``tenant`` partitions the data, ``contextId`` is the session."""
    aws = tenant_aws(tenant)
    workspace = S3Workspace(
        bucket=os.environ["ODS_DATA_BUCKET"],
        tenant_id=tenant,
        workspace_id="default",
        client=aws.s3,
    )
    return Agent(
        workspace=workspace,
        session_id=context_id,
        tenant_id=tenant,
        config=config,
        session_manager=DynamoDBSessionManager(
            table_name=os.environ["ODS_SESSIONS_TABLE"],
            tenant_id=tenant,
            session_id=context_id,
            client=ddb,
        ),
        context_store=DynamoDBContextStore(
            table_name=os.environ["ODS_CONTEXT_TABLE"],
            tenant_id=tenant,
            workspace=workspace,
            client=ddb,
        ),
        skill_store=S3SkillStore(
            bucket=os.environ["ODS_SKILLS_BUCKET"],
            tenant_id=tenant,
            client=aws.s3,
            fallback=DesktopSkillStore(),  # the built-in skills
            mode=OpenDataSciMode.CLOUD,  # hides desktop-only skills
        ),
        background_task_manager=DynamoDBBackgroundTaskManager(
            table_name=os.environ["ODS_TASKS_TABLE"],
            tenant_id=tenant,
            session_id=context_id,
            client=ddb,
            outputs_bucket=os.environ["ODS_OUTPUTS_BUCKET"],
            s3_client=aws.s3,
        ),
        sandbox_factory=aws.sandbox_factory,
        # The tenant's MCP servers; credentials come from its Secrets Manager secrets.
        mcp_server_store=S3MCPServerStore(
            bucket=os.environ["ODS_CONFIG_BUCKET"],
            tenant_id=tenant,
            client=aws.s3,
            secrets_client=aws.secrets,
        ),
        checkpointer=checkpointer,
    )


app = FastAPI(title="OpenDataSci on AWS")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# For several replicas, also pass `task_store=` a shared A2A task store, e.g. the
# SDK's DatabaseTaskStore on Aurora/RDS; the default keeps A2A task records in
# this process's memory. Either way, the routes keep tasks per tenant. See
# docs/api/a2a.md.
card = agent_card(url=os.environ.get("ODS_PUBLIC_URL", "http://localhost:8080") + RPC_URL)
app.router.routes.extend(create_a2a_routes(build_agent, card, rpc_url=RPC_URL))
