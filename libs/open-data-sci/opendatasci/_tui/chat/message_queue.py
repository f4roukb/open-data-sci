"""FIFO queue for user-typed chat messages submitted while the agent is busy."""

import itertools
from datetime import datetime

from pydantic import Field

from opendatasci._utils.datetime_utils import datetime_now
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel


class PendingMessage(FrozenStrictBaseModel):
    """A user-typed message queued while the agent was processing a previous turn.

    ``created_at`` is stamped at enqueue time so it still reflects when the
    message actually arrived, even if it sits queued for a while before
    being processed.

    A ``when_done`` message (``/when-done``) waits until the agent has given
    its final answer; the others go as soon as the agent is free.
    """

    id: int
    content: str
    display: str
    when_done: bool = False
    created_at: datetime = Field(default_factory=datetime_now)


class PendingMessageQueue:
    """Unbounded FIFO queue of user messages submitted while the agent is running."""

    def __init__(self) -> None:
        self._items: list[PendingMessage] = []
        self._next_id = itertools.count(1)

    def enqueue(self, content: str, display: str, *, when_done: bool = False) -> PendingMessage:
        """Queue a message and return it; *when_done* holds it until the agent's final answer."""
        message = PendingMessage(
            id=next(self._next_id),
            content=content,
            display=display,
            when_done=when_done,
        )
        self._items.append(message)
        return message

    def pop_next(self) -> PendingMessage | None:
        """Remove and return the oldest queued message, or ``None`` if empty."""
        return self._items.pop(0) if self._items else None

    def has_ready(self) -> bool:
        """Whether a message waits for the agent to be free (not a ``when_done`` one)."""
        return any(not message.when_done for message in self._items)

    def drain_ready(self) -> list[PendingMessage]:
        """Remove and return the messages that wait for the agent to be free, in
        arrival order, leaving the ``when_done`` ones."""
        ready = [message for message in self._items if not message.when_done]
        self._items = [message for message in self._items if message.when_done]
        return ready

    def pop_when_done(self) -> PendingMessage | None:
        """Remove and return the oldest ``when_done`` message, or ``None``."""
        for index, message in enumerate(self._items):
            if message.when_done:
                return self._items.pop(index)
        return None

    def cancel_all(self) -> list[PendingMessage]:
        """Remove and return every queued message."""
        removed, self._items = self._items, []
        return removed

    def cancel_last(self) -> PendingMessage | None:
        """Remove and return the most recently queued message, or ``None`` if empty."""
        return self._items.pop() if self._items else None

    def is_empty(self) -> bool:
        return not self._items

    def __len__(self) -> int:
        return len(self._items)
