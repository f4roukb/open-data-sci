"""Messaging between agents running in the same workspace.

Each agent — one per session — announces itself while it runs, can list the
other running agents, and can message one of them or all of them. Messages
reach an agent's model as :class:`~opendatasci.memory.messages.AgentToAgentMessage`.
"""

import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from enum import StrEnum, auto
from typing import Any, Self

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.memory.messages import AgentToAgentMessage


class AgentType(StrEnum):
    """Whether an agent is a session's main agent or a worker one started."""

    AGENT = auto()
    WORKER = auto()


def new_agent_id() -> str:
    """Return a new agent ID: 8 hex characters, short enough for a model to copy reliably."""
    return uuid.uuid4().hex[:8]


class AgentInfo(FrozenStrictBaseModel):
    """Another agent running in the same workspace.

    Attributes:
        agent_id: The agent's identifier.
        agent_type: Whether it is a session's main agent or a worker.
        started_at: When the agent started.
    """

    agent_id: str
    agent_type: AgentType
    started_at: datetime


class InterAgentMessage(FrozenStrictBaseModel):
    """A message received from another agent.

    Attributes:
        message_id: Unique identifier of the message.
        sender_id: The sending agent's identifier.
        content: The message text.
        sent_at: When it was sent.
    """

    message_id: str
    sender_id: str
    content: str
    sent_at: datetime

    def for_recipient(self) -> str:
        """The message as the receiving agent's model reads it, naming the sender."""
        return f"Agent {self.sender_id} messaged you:\n\n{self.content}"


class BaseCrossSessionCommunicationManager(ABC):
    """Lets agents in the same workspace find and message each other.

    You create one for a workspace and pass it to an agent; the agent binds it
    to its own ID with :meth:`for_agent`. A bound manager is used as an async
    context manager: the agent is listed to others, and can receive messages,
    from :meth:`start` until :meth:`stop`.
    """

    @property
    @abstractmethod
    def agent_id(self) -> str:
        """The bound agent's identifier.

        Raises:
            RuntimeError: if the manager is not bound to an agent.
        """

    @abstractmethod
    def for_agent(
        self, agent_id: str, agent_type: AgentType = AgentType.AGENT
    ) -> "BaseCrossSessionCommunicationManager":
        """Return a manager for this workspace, bound to the agent *agent_id*."""

    @abstractmethod
    async def start(self) -> None:
        """Announce this agent to the others in the workspace."""

    @abstractmethod
    async def stop(self) -> None:
        """Withdraw this agent; undelivered messages to it are dropped."""

    @abstractmethod
    async def list_agents(self) -> list[AgentInfo]:
        """Return the other agents currently running in the workspace."""

    @abstractmethod
    async def send(self, content: str, *, agent_id: str | None) -> list[str]:
        """Send *content* to *agent_id*, or to every other agent when ``None``.

        Returns the identifiers of the agents it was delivered to.

        Raises:
            ValueError: if *agent_id* is this agent's own identifier.
            LookupError: if no running agent has identifier *agent_id*.
        """

    @abstractmethod
    async def receive(self) -> list[InterAgentMessage]:
        """Remove and return the messages received so far, oldest first."""

    @abstractmethod
    def has_messages(self) -> bool:
        """Cheap, non-blocking check: ``True`` iff :meth:`receive` would return messages."""

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.stop()


def to_agent_to_agent_message(message: InterAgentMessage) -> AgentToAgentMessage:
    """Render *message* for the receiving agent's model, naming the sender."""
    return AgentToAgentMessage(
        content=to_text_content_blocks(message.for_recipient()),
        created_at=message.sent_at,
    )
