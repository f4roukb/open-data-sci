"""Communication between agents running in the same workspace."""

from opendatasci.communication.base import (
    AgentInfo,
    AgentType,
    BaseCrossSessionCommunicationManager,
    InterAgentMessage,
    new_agent_id,
)

__all__ = [
    "AgentInfo",
    "AgentType",
    "BaseCrossSessionCommunicationManager",
    "InterAgentMessage",
    "new_agent_id",
]
