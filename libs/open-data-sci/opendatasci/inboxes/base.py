"""Inboxes: where what an agent is sent waits until it reads it."""

from abc import ABC, abstractmethod
from typing import override

__all__ = ["BaseInbox", "MemoryInbox"]


class BaseInbox[Message](ABC):
    """Messages left for one reader, kept until it reads them."""

    @abstractmethod
    async def write(self, message: Message) -> None:
        """Leave *message* for the reader.

        Args:
            message: The message.
        """

    @abstractmethod
    async def read(self, drain: bool = True) -> list[Message]:
        """The unread messages, oldest first.

        Args:
            drain: Whether they are read now, and never given again; ``False``
                only looks, leaving them unread.
        """


class MemoryInbox[Message](BaseInbox[Message]):
    """An inbox in this process's memory, lost with it."""

    def __init__(self) -> None:
        self._messages: list[Message] = []

    @override
    async def write(self, message: Message) -> None:
        self._messages.append(message)

    @override
    async def read(self, drain: bool = True) -> list[Message]:
        messages = list(self._messages)
        if drain:
            self._messages.clear()
        return messages
