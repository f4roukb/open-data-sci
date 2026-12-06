"""Session managers: map a session to its conversation threads.

A :class:`~opendatasci.session.threads.SessionThread` identifies one conversation in
the graph checkpointer.  Clearing the conversation creates a new thread,
abandoning the old one, so no checkpointed state survives.  Keeping the
session → threads mapping out of the :class:`~opendatasci.agents.agents.Agent`
keeps the agent itself stateless about thread identity: a cloud deployment
can supply a :class:`BaseSessionManager` backed by shared storage and run the
agent in a stateless microservice.
"""

import uuid
from abc import ABC, abstractmethod


class BaseSessionManager(ABC):
    """Tracks the conversation threads of a single session."""

    async def get_or_create_thread(self) -> uuid.UUID:
        """Return the session's current thread, creating the first one if needed."""
        try:
            return await self.get_current_thread()
        except LookupError:
            return await self.create_thread()

    @abstractmethod
    async def create_thread(self) -> uuid.UUID:
        """Create a new thread for the session and make it current."""
        ...

    @abstractmethod
    async def get_current_thread(self) -> uuid.UUID:
        """Return the session's current thread.

        Raises:
            LookupError: if the session has no threads yet.
        """
        ...
