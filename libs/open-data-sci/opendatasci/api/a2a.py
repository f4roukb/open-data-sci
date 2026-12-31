"""Serve an agent over the A2A protocol (https://a2a-protocol.org).

:func:`create_a2a_routes` returns Starlette routes — the Agent Card and the
JSON-RPC endpoint, with streaming — to mount in your own ASGI app (Starlette,
FastAPI, ...).

Each request runs on a fresh agent built by your ``agent_factory`` from the
request's A2A ``tenant`` and ``contextId``, so the service itself keeps no
state: give the agent stores partitioned by that tenant (and keyed by the
context id as the session id) and conversations continue across requests and
replicas. A2A does not authenticate the tenant: check in your app that the
caller may act for it before the request reaches these routes.

A2A task records are kept per tenant, whatever the task store, so a task id
from one tenant finds nothing in another.

When the agent asks a question or needs approval for a command, the task moves
to ``input-required``; the client's next message on the task is the answer
("yes"/"no" for approvals).
"""

import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from typing import override

from a2a.auth.user import User
from a2a.helpers import new_task, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    ServerCallContextBuilder,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore, TaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    ListTasksRequest,
    ListTasksResponse,
    Message,
    Task,
    TaskState,
)
from starlette.routing import Route

from opendatasci._utils.version import package_version
from opendatasci.agents.agents import BaseOpenDataSciAgent, Invocation
from opendatasci.streaming import (
    AgentStreamEvent,
    ApprovalRequiredEvent,
    ErrorEvent,
    InputRequiredEvent,
    ResponseEvent,
    ToolCallEvent,
)

__all__ = ["agent_card", "create_a2a_routes"]

AgentFactory = Callable[[str, str], AbstractAsyncContextManager[BaseOpenDataSciAgent]]
"""Builds the agent for a request from its A2A ``(tenant, context_id)``."""

_APPROVALS = {"y", "yes", "approve", "approved"}


def agent_card(
    *,
    url: str,
    name: str = "OpenDataSci",
    description: str = "Data science agent: explores, analyses and models your datasets.",
) -> AgentCard:
    """The Agent Card, which tells clients what the agent does and where it is.

    Args:
        url: Where clients send requests: the service's public address, with the
            ``rpc_url`` of :func:`create_a2a_routes`.
        name: The agent's name.
        description: What it does, for the clients that choose among agents.
    """
    return AgentCard(
        name=name,
        description=description,
        version=package_version(),
        supported_interfaces=[AgentInterface(url=url, protocol_binding="JSONRPC")],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[
            AgentSkill(
                id="data-science",
                name="Data science",
                description=description,
                tags=["data science", "analysis", "machine learning"],
            )
        ],
    )


def create_a2a_routes(
    agent_factory: AgentFactory,
    card: AgentCard,
    *,
    rpc_url: str = "/",
    task_store: TaskStore | None = None,
    context_builder: ServerCallContextBuilder | None = None,
) -> list[Route]:
    """The routes that serve an agent over A2A, to add to your web app.

    Args:
        agent_factory: Makes the agent for a message, from its tenant and its
            ``contextId``. The agent is closed when its turn ends or pauses.
        card: What :func:`agent_card` returns, served at
            ``/.well-known/agent-card.json``.
        rpc_url: The path that takes requests.
        task_store: Where A2A tasks are kept. In memory by default; share one
            between several copies of the service.
        context_builder: Says who is calling, from the HTTP request. Set the
            tenant there.
    """
    handler = DefaultRequestHandler(
        agent_executor=_AgentExecutor(agent_factory),
        task_store=_TenantTaskStore(task_store or InMemoryTaskStore()),
        agent_card=card,
    )
    return [
        *create_agent_card_routes(card),
        *create_jsonrpc_routes(handler, rpc_url, context_builder=context_builder),
    ]


class _TenantUser(User):
    """The request's user, named after its tenant too, so stores that keep tasks
    per user (the SDK's default) keep them per tenant."""

    def __init__(self, tenant: str, user: User) -> None:
        self._tenant = tenant
        self._user = user

    @property
    @override
    def is_authenticated(self) -> bool:
        return self._user.is_authenticated

    @property
    @override
    def user_name(self) -> str:
        return json.dumps([self._tenant, self._user.user_name])


class _TenantTaskStore(TaskStore):
    """Passes each call to *store* with the request's user scoped to its tenant.

    The tenant is known only once the request is parsed, so it is applied here,
    on every call, rather than when the call context is built.
    """

    def __init__(self, store: TaskStore) -> None:
        self._store = store

    @staticmethod
    def _scoped(context: ServerCallContext) -> ServerCallContext:
        return context.model_copy(update={"user": _TenantUser(context.tenant, context.user)})

    @override
    async def save(self, task: Task, context: ServerCallContext) -> None:
        await self._store.save(task, self._scoped(context))

    @override
    async def get(self, task_id: str, context: ServerCallContext) -> Task | None:
        return await self._store.get(task_id, self._scoped(context))

    @override
    async def list(self, params: ListTasksRequest, context: ServerCallContext) -> ListTasksResponse:
        return await self._store.list(params, self._scoped(context))

    @override
    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        await self._store.delete(task_id, self._scoped(context))


class _AgentExecutor(AgentExecutor):
    def __init__(self, agent_factory: AgentFactory) -> None:
        self._agent_factory = agent_factory

    @override
    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        assert context.task_id and context.context_id  # set by the request handler
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        if context.current_task is None:
            history = [context.message] if context.message else []
            task = new_task(
                context.task_id, context.context_id, TaskState.TASK_STATE_SUBMITTED, history=history
            )
            await event_queue.enqueue_event(task)
        await updater.start_work()
        text = context.get_user_input()
        async with self._agent_factory(context.tenant, context.context_id) as agent:
            if not await agent.is_user_input_required():
                events = agent.astream(Invocation.from_text(text))
                await _report(events, updater)
                return
            if await agent.is_approval_required():
                approved = text.strip().lower() in _APPROVALS
                await _report(agent.resume_with_approval(approved), updater)
            else:
                await _report(agent.resume_with_input(text), updater)

    @override
    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        assert context.task_id and context.context_id
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


async def _report(events: AsyncIterator[AgentStreamEvent], updater: TaskUpdater) -> None:
    async for event in events:
        if isinstance(event, ToolCallEvent):
            message = _message(updater, event.summary or event.tool)
            await updater.update_status(TaskState.TASK_STATE_WORKING, message=message)
        elif isinstance(event, ResponseEvent):
            await updater.add_artifact([new_text_part(event.content)], name="response")
            await updater.complete()
        elif isinstance(event, ErrorEvent):
            await updater.failed(_message(updater, event.content))
        elif isinstance(event, InputRequiredEvent):
            choices = "".join(f"\n- {choice}" for choice in event.choices)
            await updater.requires_input(_message(updater, event.content + choices))
        elif isinstance(event, ApprovalRequiredEvent):
            details = "\n\n".join(filter(None, [event.description, event.heads_up]))
            question = f"Approve running `{event.command}`? Reply yes or no.\n\n{details}"
            await updater.requires_input(_message(updater, question.strip()))


def _message(updater: TaskUpdater, text: str) -> Message:
    return updater.new_agent_message([new_text_part(text)])
