"""Unit tests for opendatasci.session.base."""

import uuid

from opendatasci.session import BaseSessionManager


class _InMemorySessionManager(BaseSessionManager):
    def __init__(self) -> None:
        self.threads: list[uuid.UUID] = []

    async def create_thread(self) -> uuid.UUID:
        self.threads.append(uuid.uuid4())
        return self.threads[-1]

    async def get_current_thread(self) -> uuid.UUID:
        if not self.threads:
            raise LookupError("no threads")
        return self.threads[-1]


class TestGetOrCreateThread:
    async def test_creates_the_first_thread(self) -> None:
        manager = _InMemorySessionManager()
        thread_id = await manager.get_or_create_thread()
        assert manager.threads == [thread_id]

    async def test_reuses_the_current_thread(self) -> None:
        manager = _InMemorySessionManager()
        first = await manager.get_or_create_thread()
        assert await manager.get_or_create_thread() == first
        assert manager.threads == [first]
