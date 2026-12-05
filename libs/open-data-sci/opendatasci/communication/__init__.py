"""Communication between agents running in the same workspace."""

from opendatasci.communication.base import (
    AgentInfo,
    BaseCrossSessionCommunicationManager,
    InterAgentMessage,
)
from opendatasci.communication.local import LocalCrossSessionCommunicationManager

__all__ = [
    "AgentInfo",
    "BaseCrossSessionCommunicationManager",
    "InterAgentMessage",
    "LocalCrossSessionCommunicationManager",
]
