"""Messaging between agents running in the same workspace.

Each agent — one per session — announces itself while it runs, can list the
other running agents, and can message one of them or all of them. Messages
reach an agent's model as :class:`~opendatasci.memory.messages.AgentToAgentMessage`.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Self

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.memory.messages import AgentToAgentMessage, MessageOrigin


class AgentInfo(FrozenStrictBaseModel):
    """Another agent running in the same workspace.

    Attributes:
        agent_id: The agent's identifier (its session ID).
        started_at: When the agent started.
    """

    agent_id: str
    started_at: datetime


class InterAgentMessage(FrozenStrictBaseModel):
    """A message received from another agent.

    Attributes:
        sender_id: The sending agent's identifier.
        content: The message text.
        sent_at: When it was sent.
    """

    sender_id: str
    content: str
    sent_at: datetime


class BaseCrossSessionCommunicationManager(ABC):
    """Lets agents in the same workspace find and message each other.

    Use as an async context manager: the agent is listed to others, and can
    receive messages, from :meth:`start` until :meth:`stop`.
    """

    @property
    @abstractmethod
    def agent_id(self) -> str:
        """This agent's identifier."""

    @abstractmethod
    def for_agent(self, agent_id: str) -> "BaseCrossSessionCommunicationManager":
        """Return a manager for another agent in the same workspace, e.g. a worker this agent starts."""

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
    text = (
        f"Message from agent {message.sender_id}, another agent working in this "
        f"workspace (reply with message_agent if needed):\n\n{message.content}"
    )
    return AgentToAgentMessage(
        content=to_text_content_blocks(text),
        origin=MessageOrigin.AGENT,
        created_at=message.sent_at,
    )
