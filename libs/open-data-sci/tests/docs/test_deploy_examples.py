"""The code in the deployment pages, run as it is written, on a stand-in for AWS."""

import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver
from moto import mock_aws
from starlette.applications import Starlette

from opendatasci import Agent, Invocation, OpenDataSciConfig
from opendatasci.api.a2a import agent_card, create_a2a_routes
from opendatasci.configs import OpenDataSciMode
from opendatasci.sandbox import BaseStatelessSandbox, BaseStatelessSandboxFactory
from opendatasci.streaming import ResponseEvent
from opendatasci.tasks import BackgroundTaskStatus
from tests.component.model_server import ModelServer, tools_offered
from tests.docs.test_examples import _all, _code


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    pytest.importorskip("langgraph_checkpoint_aws")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    with mock_aws():
        _code("deploy/aws.md", "create_tables")["create_tables"](
            boto3.client("dynamodb", region_name="us-east-1")
        )
        s3 = boto3.client("s3", region_name="us-east-1")
        for bucket in ("ods-data", "ods-skills", "ods-settings", "ods-outputs"):
            s3.create_bucket(Bucket=bucket)
        yield


def _cloud(model: ModelServer) -> OpenDataSciConfig:
    return model.config(mode=OpenDataSciMode.CLOUD)


class _NoSandboxFactory(BaseStatelessSandboxFactory):
    """In place of a real sandbox, which these conversations don't use."""

    def __init__(self, **_settings: Any) -> None:
        pass

    @asynccontextmanager
    async def create(
        self, workspace: str | None = None, *, session_temp_dir: Path | None = None
    ) -> AsyncIterator[Any]:
        yield MagicMock(spec=BaseStatelessSandbox, controls_network=False, can_expose_ports=False)


async def _ask(agent: Agent, text: str) -> Any:
    async with agent:
        return (await _all(agent.astream(Invocation.from_text(text))))[-1]


async def test_the_aws_agent_carries_on_a_conversation_from_any_process(
    aws: None, model: ModelServer
) -> None:
    guide = _code("deploy/aws.md", "build_agent")
    guide["config"] = _cloud(model)
    guide["AgentCoreSandboxFactory"] = _NoSandboxFactory
    boto3.client("s3", region_name="us-east-1").put_object(
        Bucket="ods-skills",
        Key="acme/skills/churn/SKILL.md",
        Body=b"---\nname: churn\ndescription: d\n---\nx",
    )
    model.will_reply("Hello, Ana.", "You are Ana.", "I don't know you.")
    assert await _ask(guide["build_agent"]("acme", "c1"), "I am Ana") == ResponseEvent(
        content="Hello, Ana."
    )
    await _ask(guide["build_agent"]("acme", "c1"), "Who am I?")
    assert "I am Ana" in str(model.last_request["messages"])
    assert "view_image" not in tools_offered(model.last_request)
    await _ask(guide["build_agent"]("globex", "c1"), "Who am I?")
    assert "I am Ana" not in str(model.last_request["messages"])

    skills = await guide["build_agent"]("acme", "c1")._skill_store.list_skills()
    assert set(skills) == {
        "churn", "data-science", "machine-learning", "quantitative-analysis",
    }  # fmt: skip


async def test_the_progress_of_tasks_is_read_from_another_process(
    aws: None, model: ModelServer
) -> None:
    guide = _code("deploy/aws.md", "build_agent")
    progress = _code("deploy/aws.md", "progress")["progress"]

    async def work(_task_id: uuid.UUID) -> str:
        return "Done."

    manager = guide["build_agent"]("acme", "c1").task_manager
    task_id = await manager.submit_task(work, "Export")
    async for _ in manager.listen_task_updates():
        break
    assert (await manager.get_task(task_id)).status is BackgroundTaskStatus.COMPLETED
    dynamodb = boto3.client("dynamodb", region_name="us-east-1")
    assert await progress(dynamodb, "acme", "c1") == ["Export: completed"]
    assert await progress(dynamodb, "globex", "c1") == []


async def test_a_tenants_session_acts_as_its_role(aws: None) -> None:
    session = _code("deploy/tenants.md", "tenant_session")["tenant_session"]("acme")
    identity = session.client("sts", region_name="us-east-1").get_caller_identity()
    assert identity["Arn"].endswith("assumed-role/ods-tenant-acme/acme")


async def test_each_tenant_has_its_own_agents(
    model: ModelServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    guide = _code("deploy/tenants.md", "build_agent")
    assert isinstance(guide["checkpointer"], MemorySaver)
    guide["config"] = _cloud(model)
    guide["sandbox_factory"] = _NoSandboxFactory()
    model.will_reply("Hello.", "Hello.")
    await _ask(guide["build_agent"]("acme", "c1"), "I am Ana")
    await _ask(guide["build_agent"]("globex", "c1"), "Who am I?")
    assert "I am Ana" not in str(model.last_request["messages"])
    with pytest.raises(ValueError, match="Invalid tenant"):
        guide["build_agent"]("../acme", "c1")


async def test_the_tenant_is_the_callers(model: ModelServer) -> None:
    builder = _code("deploy/a2a.md", "build")["TenantFromToken"]({"k1": "acme"})
    tenants: list[str] = []

    @asynccontextmanager
    async def build_agent(tenant: str, _context_id: str) -> AsyncIterator[Any]:
        tenants.append(tenant)

        async def astream(_invocation: Any) -> AsyncIterator[Any]:
            yield ResponseEvent(content="Hi.")

        async def is_user_input_required() -> bool:
            return False

        yield MagicMock(astream=astream, is_user_input_required=is_user_input_required)

    routes = create_a2a_routes(
        build_agent, agent_card(url="http://test/a2a"), rpc_url="/a2a", context_builder=builder
    )
    transport = httpx.ASGITransport(app=Starlette(routes=routes))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

        async def send(token: str, **params: str) -> httpx.Response:
            message = {"messageId": "1", "role": "ROLE_USER", "parts": [{"text": "x"}]}
            request = {"jsonrpc": "2.0", "id": 1, "method": "SendMessage"}
            return await client.post(
                "/a2a",
                json={**request, "params": {"message": message, **params}},
                headers={"A2A-Version": "1.0", "Authorization": f"Bearer {token}"},
            )

        assert "Hi." in (await send("k1")).text
        assert "does not match" in (await send("k1", tenant="globex")).text
        assert (await send("k2")).status_code == 401
        assert tenants == ["acme"]
        assert (await client.get("/.well-known/agent-card.json")).status_code == 200


async def test_the_service_answers_over_a2a(
    workspace: Path, model: ModelServer, python_env: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from opendatasci.agents import agents_factory

    monkeypatch.chdir(workspace)
    (workspace / "data").mkdir()
    monkeypatch.setattr(agents_factory, "OpenDataSciConfig", model.config)
    monkeypatch.setattr(agents_factory, "DesktopSandboxFactory", _NoSandboxFactory)
    app = _code("deploy/a2a.md", "build_agent")["app"]
    model.will_reply("Up 10%.")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        message = {"messageId": "1", "role": "ROLE_USER", "parts": [{"text": "x"}]}
        response = await client.post(
            "/a2a",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "SendMessage",
                "params": {"message": message},
            },
            headers={"A2A-Version": "1.0"},
        )
    task = response.json()["result"]["task"]
    assert task["status"]["state"] == "TASK_STATE_COMPLETED"
    assert task["artifacts"][0]["name"] == "response"
    assert task["artifacts"][0]["parts"][0]["text"] == "Up 10%."
