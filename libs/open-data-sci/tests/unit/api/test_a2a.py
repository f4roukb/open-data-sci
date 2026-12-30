"""Unit tests for opendatasci.api.a2a (A2A protocol routes)."""

import contextlib
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from a2a.server.tasks import InMemoryTaskStore
from starlette.applications import Starlette

from opendatasci.api.a2a import agent_card, create_a2a_routes
from opendatasci.streaming import (
    AgentStreamEvent,
    ApprovalRequiredEvent,
    ErrorEvent,
    InputRequiredEvent,
    ResponseEvent,
    ToolCallEvent,
)

URL = "http://test"


class _FakeAgent:
    """Scripted stand-in for Agent: replies with the next queued turn of events."""

    def __init__(self, turns: list[list[AgentStreamEvent]], calls: list[tuple[str, Any]]) -> None:
        self._turns = turns
        self._calls = calls
        self._pending: str | None = None

    async def __aenter__(self) -> "_FakeAgent":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def is_user_input_required(self) -> bool:
        return self._pending is not None

    async def is_approval_required(self) -> bool:
        return self._pending == "approval"

    async def _turn(self) -> AsyncIterator[AgentStreamEvent]:
        for event in self._turns.pop(0):
            if isinstance(event, InputRequiredEvent):
                self._pending = "input"
            elif isinstance(event, ApprovalRequiredEvent):
                self._pending = "approval"
            yield event

    async def astream(self, invocation: Any) -> AsyncIterator[AgentStreamEvent]:
        self._calls.append(("astream", invocation.content[0]["text"]))
        async for event in self._turn():
            yield event

    async def resume_with_input(self, answer: str) -> AsyncIterator[AgentStreamEvent]:
        if self._pending != "input":
            raise RuntimeError("a different kind of input is pending")
        self._pending = None
        self._calls.append(("input", answer))
        async for event in self._turn():
            yield event

    async def resume_with_approval(self, approved: bool) -> AsyncIterator[AgentStreamEvent]:
        if self._pending != "approval":
            raise RuntimeError("a different kind of input is pending")
        self._pending = None
        self._calls.append(("approval", approved))
        async for event in self._turn():
            yield event


class _Harness:
    def __init__(self, *turns: list[AgentStreamEvent], task_store: Any = None) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.sessions: list[tuple[str, str]] = []
        self._agents: dict[tuple[str, str], _FakeAgent] = {}
        self._turns = list(turns)
        routes = create_a2a_routes(
            self._factory, agent_card(url=URL + "/a2a"), rpc_url="/a2a", task_store=task_store
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=Starlette(routes=routes)), base_url=URL
        )

    def _factory(self, tenant: str, context_id: str) -> _FakeAgent:
        self.sessions.append((tenant, context_id))
        # One agent per session, standing in for state kept by the session's stores.
        key = (tenant, context_id)
        if key not in self._agents:
            self._agents[key] = _FakeAgent(self._turns, self.calls)
        return self._agents[key]

    async def send(
        self, text: str, *, context_id: str = "ctx", task_id: str = "", tenant: str = ""
    ) -> dict[str, Any]:
        message: dict[str, Any] = {
            "messageId": uuid.uuid4().hex,
            "role": "ROLE_USER",
            "parts": [{"text": text}],
            "contextId": context_id,
        }
        if task_id:
            message["taskId"] = task_id
        params: dict[str, Any] = {"message": message}
        if tenant:
            params["tenant"] = tenant
        response = await self.client.post(
            "/a2a",
            json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": params},
            headers={"A2A-Version": "1.0"},
        )
        body = response.json()
        assert "error" not in body, body
        return body["result"]["task"]  # type: ignore[no-any-return]

    async def get_task(self, task_id: str, *, tenant: str = "") -> dict[str, Any]:
        params: dict[str, Any] = {"id": task_id}
        if tenant:
            params["tenant"] = tenant
        response = await self.client.post(
            "/a2a",
            json={"jsonrpc": "2.0", "id": 1, "method": "GetTask", "params": params},
            headers={"A2A-Version": "1.0"},
        )
        return response.json()  # type: ignore[no-any-return]

    async def stream(self, text: str) -> list[dict[str, Any]]:
        message = {
            "messageId": uuid.uuid4().hex,
            "role": "ROLE_USER",
            "parts": [{"text": text}],
            "contextId": "ctx",
        }
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "SendStreamingMessage",
            "params": {"message": message},
        }
        events = []
        async with self.client.stream(
            "POST", "/a2a", json=request, headers={"A2A-Version": "1.0"}
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    events.append(json.loads(line.removeprefix("data:"))["result"])
        return events


def _text(task: dict[str, Any]) -> str:
    return "".join(part.get("text", "") for part in task["status"]["message"]["parts"])


@pytest.fixture
async def harness_factory() -> AsyncIterator[Any]:
    async with contextlib.AsyncExitStack() as stack:

        def make(*turns: list[AgentStreamEvent], task_store: Any = None) -> _Harness:
            harness = _Harness(*turns, task_store=task_store)
            stack.push_async_callback(harness.client.aclose)
            return harness

        yield make


class TestAgentCard:
    async def test_served_at_well_known_path(self, harness_factory: Any) -> None:
        harness = harness_factory()
        card = (await harness.client.get("/.well-known/agent-card.json")).json()
        assert card["name"] == "OpenDataSci"
        assert card["capabilities"]["streaming"] is True
        assert card["supportedInterfaces"][0]["url"] == URL + "/a2a"

    def test_overridable_fields(self) -> None:
        card = agent_card(url=URL, name="Analyst", description="d")
        assert (card.name, card.description) == ("Analyst", "d")


class TestSendMessage:
    async def test_response_completes_the_task(self, harness_factory: Any) -> None:
        harness = harness_factory([ResponseEvent(content="42 rows")])
        task = await harness.send("count rows")
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert task["artifacts"][0]["parts"][0]["text"] == "42 rows"
        assert harness.calls == [("astream", "count rows")]

    async def test_error_fails_the_task(self, harness_factory: Any) -> None:
        harness = harness_factory([ErrorEvent(content="boom")])
        task = await harness.send("x")
        assert task["status"]["state"] == "TASK_STATE_FAILED"
        assert _text(task) == "boom"

    async def test_context_and_tenant_select_the_session(self, harness_factory: Any) -> None:
        harness = harness_factory([ResponseEvent(content="a")], [ResponseEvent(content="b")])
        await harness.send("x", context_id="c1")
        await harness.send("y", context_id="c2", tenant="acme")
        assert harness.sessions == [("", "c1"), ("acme", "c2")]


class TestTenantIsolation:
    async def test_a_task_is_visible_to_its_own_tenant(self, harness_factory: Any) -> None:
        harness = harness_factory([ResponseEvent(content="a")])
        task = await harness.send("x", tenant="acme")
        assert (await harness.get_task(task["id"], tenant="acme"))["result"]["id"] == task["id"]

    async def test_a_task_is_hidden_from_other_tenants(self, harness_factory: Any) -> None:
        harness = harness_factory([ResponseEvent(content="a")])
        task = await harness.send("x", tenant="acme")
        assert "error" in await harness.get_task(task["id"], tenant="other")
        assert "error" in await harness.get_task(task["id"])

    async def test_a_store_you_pass_is_kept_per_tenant(self, harness_factory: Any) -> None:
        # The SDK store's default owner is the user alone.
        harness = harness_factory([ResponseEvent(content="a")], task_store=InMemoryTaskStore())
        task = await harness.send("x", tenant="acme")
        assert "result" in await harness.get_task(task["id"], tenant="acme")
        assert "error" in await harness.get_task(task["id"], tenant="other")

    async def test_tenant_names_cannot_collide(self, harness_factory: Any) -> None:
        harness = harness_factory([ResponseEvent(content="a")])
        task = await harness.send("x", tenant="a/b")
        assert "error" in await harness.get_task(task["id"], tenant="a")


class TestInputRequired:
    async def test_question_then_answer(self, harness_factory: Any) -> None:
        harness = harness_factory(
            [InputRequiredEvent(content="Which column?", choices=["a", "b"])],
            [ResponseEvent(content="done")],
        )
        task = await harness.send("plot it")
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        assert "Which column?" in _text(task) and "b" in _text(task)

        task = await harness.send("a", task_id=task["id"])
        assert task["status"]["state"] == "TASK_STATE_COMPLETED"
        assert harness.calls[-1] == ("input", "a")

    @pytest.mark.parametrize(("reply", "approved"), [("yes", True), ("No", False)])
    async def test_approval(self, harness_factory: Any, reply: str, approved: bool) -> None:
        harness = harness_factory(
            [ApprovalRequiredEvent(command="pip install x", description="installs x")],
            [ResponseEvent(content="ok")],
        )
        task = await harness.send("set up")
        assert task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED"
        assert "pip install x" in _text(task)

        task = await harness.send(reply, task_id=task["id"])
        assert harness.calls[-1] == ("approval", approved)


class TestStreaming:
    async def test_progress_then_completion(self, harness_factory: Any) -> None:
        harness = harness_factory(
            [ToolCallEvent(tool="python", summary="Loading data"), ResponseEvent(content="ok")]
        )
        events = await harness.stream("go")
        updates = [e["statusUpdate"]["status"] for e in events if "statusUpdate" in e]
        progress = [s for s in updates if s["state"] == "TASK_STATE_WORKING" and "message" in s]
        assert progress and progress[0]["message"]["parts"][0]["text"] == "Loading data"
        assert updates[-1]["state"] == "TASK_STATE_COMPLETED"
