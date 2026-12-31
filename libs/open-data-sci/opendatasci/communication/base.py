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
    """What an agent is.

    Attributes:
        AGENT: The agent of a conversation.
        WORKER: A worker started by one.
    """

    AGENT = auto()
    WORKER = auto()


def new_agent_id() -> str:
    """A new agent ID: 8 characters, short enough for a model to copy."""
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

    Create one for a workspace and give it to an agent, which takes it under its
    own ID with :meth:`for_agent`. The agent is listed to the others, and can
    receive messages, from :meth:`start` until :meth:`stop`; ``async with`` calls both.
    """

    @property
    @abstractmethod
    def agent_id(self) -> str:
        """The ID of the agent it acts for.

        Raises:
            RuntimeError: If it acts for none: see :meth:`for_agent`.
        """

    @abstractmethod
    def for_agent(
        self, agent_id: str, agent_type: AgentType = AgentType.AGENT
    ) -> "BaseCrossSessionCommunicationManager":
        """The manager of the same workspace that acts for one agent.

        Args:
            agent_id: The agent's ID.
            agent_type: What it is.
        """

    @abstractmethod
    async def start(self) -> None:
        """List the agent to the others."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop listing the agent, and drop the messages it hasn't read."""

    @abstractmethod
    async def list_agents(self) -> list[AgentInfo]:
        """The other agents running in the workspace."""

    @abstractmethod
    async def send(self, content: str, *, agent_id: str | None) -> list[str]:
        """Write to another agent, or to all of them.

        Args:
            content: The message.
            agent_id: Who to write to; ``None`` for every other agent.

        Returns:
            The IDs of the agents it reached.

        Raises:
            ValueError: If *agent_id* is this agent's own.
            LookupError: If no such agent is running.
        """

    @abstractmethod
    async def receive(self) -> list[InterAgentMessage]:
        """Take the messages received since the last call, oldest first."""

    @abstractmethod
    async def has_messages(self) -> bool:
        """Whether :meth:`receive` would return any. It leaves them unread."""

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
