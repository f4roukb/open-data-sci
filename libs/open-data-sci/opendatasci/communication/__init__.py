"""Communication between agents running in the same workspace."""

from opendatasci.communication.base import (
    AgentInfo,
    AgentType,
    BaseCrossSessionCommunicationManager,
    InterAgentMessage,
    new_agent_id,
)
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

__all__ = [
    "AgentInfo",
    "AgentType",
    "BaseCrossSessionCommunicationManager",
    "InterAgentMessage",
    "DesktopCrossSessionCommunicationManager",
    "new_agent_id",
]
