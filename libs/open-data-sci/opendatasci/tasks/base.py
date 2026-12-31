"""Background tasks: their data model, the manager's interface and its details store's."""

import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import StrEnum, auto
from typing import Any, AsyncIterator, Awaitable, Callable, ClassVar
from uuid import UUID

from pydantic import Field

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci._utils.pydantic_utils import MutableStrictBaseModel
from opendatasci.memory.messages import TaskMessage

logger = logging.getLogger(__name__)

MAX_ACTIVITY_ENTRIES = 200
"""Most activity entries a task record keeps; older ones are dropped first."""
MAX_ACTIVITY_ENTRY_LEN = 32768
"""Longest activity entry kept, in characters; see :func:`truncate_activity`."""


def truncate_activity(entry: str) -> str:
    """Cut *entry* to :data:`MAX_ACTIVITY_ENTRY_LEN` characters, marking the cut."""
    if len(entry) > MAX_ACTIVITY_ENTRY_LEN:
        return entry[:MAX_ACTIVITY_ENTRY_LEN] + "... (truncated)"
    return entry


class BackgroundTaskStatus(StrEnum):
    """Where a background task is at: running, then one of the others.

    Attributes:
        RUNNING: It is not finished.
        COMPLETED: It returned a result.
        FAILED: It raised an error.
        CANCELLED: It was stopped.
    """

    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class RunMode(StrEnum):
    """How a tool runs long work, for tools that let the model choose.

    Attributes:
        FOREGROUND: The tool waits for the result.
        BACKGROUND: The tool returns at once, and the work goes on as a background task.
    """

    FOREGROUND = auto()
    BACKGROUND = auto()


class BackgroundTaskUpdateKind(StrEnum):
    """What a :class:`BackgroundTaskUpdate` reports.

    Attributes:
        PROGRESS: A monitor found its pattern in the task's activity.
        COMPLETED: The task ended, whatever the outcome.
    """

    PROGRESS = auto()
    COMPLETED = auto()


class BackgroundTaskRecord(MutableStrictBaseModel):
    """A background task, as it is now.

    Attributes:
        task_id: Its ID.
        summary: What it is, in a few words.
        status: Where it is at.
        result: What it returned, once completed.
        error: Why it failed, if it did.
        activity: What it did so far, oldest first: the latest 200 entries.
        created_at: When it started, as a Unix timestamp.
        finished_at: When it ended, if it has.
    """

    task_id: UUID
    summary: str
    status: BackgroundTaskStatus
    result: Any = None
    error: str | None = None
    activity: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    finished_at: float | None = None

    def to_markdown(self) -> str:
        """The finished task as a Markdown document, with its result."""
        return (
            f"# {self.summary}\n\ntask_id: {self.task_id}\nstatus: {self.status.value}\n\n"
            f"## Result\n\n{self.result}\n"
        )

    def to_update_message(self) -> TaskMessage:
        """The finished task as a message for the model."""
        if self.status == BackgroundTaskStatus.COMPLETED:
            text = f"Background task '{self.summary}' finished:\n\n{self.result}"
        elif self.status == BackgroundTaskStatus.FAILED:
            text = f"Background task '{self.summary}' failed: {self.error}"
        else:
            text = f"Background task '{self.summary}' was cancelled."
        return TaskMessage(
            content=to_text_content_blocks(text), created_at=datetime.now(timezone.utc)
        )


class BackgroundTaskUpdate(MutableStrictBaseModel):
    """News of a background task: it ended, or a monitor found its pattern.

    Attributes:
        update_id: The update's ID.
        task_id: The task's ID.
        kind: Which of the two it is.
        summary: What the task is, in a few words.
        status: How the task ended.
        result: What it returned, if it completed.
        error: Why it failed, if it did.
        monitor_id: The monitor that found its pattern.
        pattern: That pattern.
        matched_texts: What matched it.
        created_at: When this happened, as a Unix timestamp.
    """

    update_id: UUID
    task_id: UUID
    kind: BackgroundTaskUpdateKind
    summary: str
    status: BackgroundTaskStatus | None = None
    result: Any = None
    error: str | None = None
    monitor_id: UUID | None = None
    pattern: str | None = None
    matched_texts: list[str] | None = None
    created_at: float = Field(default_factory=time.time)

    def to_message(self) -> TaskMessage:
        """The update as a message for the model."""
        if self.kind == BackgroundTaskUpdateKind.PROGRESS:
            matches = "\n".join(
                f"Match {i}: {matched_text}"
                for i, matched_text in enumerate(self.matched_texts or [])
            )
            text = (
                f"monitor(id={self.monitor_id}) fired on the activity log of "
                f"task(id={self.task_id}). This monitor will not fire again, so create a new "
                f"one if you really need it.\n\n"
                f"This monitor caught the following from the task's activity log:\n\n"
                f"{matches}"
            )
        elif self.kind == BackgroundTaskUpdateKind.COMPLETED:
            if self.status == BackgroundTaskStatus.COMPLETED:
                text = f"Background task '{self.summary}' finished:\n\n{self.result}"
            elif self.status == BackgroundTaskStatus.FAILED:
                text = f"Background task '{self.summary}' failed: {self.error}"
            else:
                text = f"Background task '{self.summary}' was cancelled."
        else:
            raise ValueError(f"Unknown BackgroundTaskUpdateKind: {self.kind!r}")
        return TaskMessage(
            content=to_text_content_blocks(text),
            created_at=datetime.fromtimestamp(self.created_at, tz=timezone.utc),
        )


class BackgroundTaskUpdateEvent(MutableStrictBaseModel):
    """Says that there is news of a task, to read with
    :meth:`BaseBackgroundTaskManager.pull_task_updates`.

    Attributes:
        task_id: The task's ID.
        update_id: The update's ID.
    """

    task_id: UUID
    update_id: UUID


class BaseBackgroundTaskManager(ABC):
    """Starts, follows and stops background tasks, for the agent and for your code."""

    @abstractmethod
    async def submit_task(self, work: Callable[[UUID], Awaitable[Any]], summary: str) -> UUID:
        """Start *work* in the background, and return its task's ID.

        Args:
            work: The work, given the task's ID. What it returns is the task's result.
            summary: What it is, in a few words.
        """

    @abstractmethod
    async def cancel_task(self, task_id: UUID) -> bool:
        """Ask a task to stop. Only tasks running in this process can be stopped.

        Args:
            task_id: The task.

        Returns:
            Whether there is such a task.
        """

    @abstractmethod
    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        """A task as it is now, or ``None`` if there is no such task.

        Args:
            task_id: The task.
        """

    @abstractmethod
    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        """All the tasks known, finished or not, oldest first."""

    @abstractmethod
    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        """Save a task's record, e.g. from another process that runs the task.

        Args:
            record: The record. It replaces the one with the same ``task_id``, if any.
        """

    @abstractmethod
    async def push_activity(self, task_id: UUID, entry: str) -> None:
        """Add an entry to a task's activity. Does nothing if there is no such task.

        Args:
            task_id: The task.
            entry: What it did, e.g. a line of output.
        """

    @abstractmethod
    async def record_task_update(
        self,
        task_id: UUID,
        kind: BackgroundTaskUpdateKind,
        summary: str,
        status: BackgroundTaskStatus | None = None,
        result: Any = None,
        error: str | None = None,
        monitor_id: UUID | None = None,
        pattern: str | None = None,
        matched_texts: list[str] | None = None,
    ) -> UUID:
        """Record news of a task, for :meth:`listen_task_updates` and
        :meth:`pull_task_updates`. The manager calls it itself when a task ends or
        a monitor finds its pattern.

        The arguments are the fields of :class:`BackgroundTaskUpdate`.

        Returns:
            The update's ID.
        """

    @abstractmethod
    async def monitor_task(self, task_id: UUID, regex_patterns: list[str]) -> list[UUID]:
        """Watch a task's activity for patterns, one monitor each.

        The first new entry that matches gives one update, of kind
        :attr:`BackgroundTaskUpdateKind.PROGRESS`, and ends the monitor.

        Args:
            task_id: The task.
            regex_patterns: Regular expressions. One already watched keeps its monitor.

        Returns:
            The monitors' IDs, in the order of the patterns; none if there is no such task.

        Raises:
            re.error: If a pattern is not valid. No monitor is then added.
        """

    @abstractmethod
    async def list_task_monitors(self, task_id: UUID) -> dict[UUID, str]:
        """The patterns watched in a task's activity, by monitor ID.

        Args:
            task_id: The task.
        """

    @abstractmethod
    def listen_task_updates(self) -> AsyncIterator[BackgroundTaskUpdateEvent]:
        """Wait for news of any task, and yield an event for each update.

        Each event is given once, so have a single listener. Listening doesn't
        read the updates: :meth:`pull_task_updates` does.
        """

    @abstractmethod
    async def pull_task_updates(self) -> list[BackgroundTaskUpdate]:
        """Take the updates nobody has read yet, without waiting for more.

        The agent takes them too, after each step of a turn.
        """

    @abstractmethod
    async def has_task_updates(self) -> bool:
        """Whether :meth:`pull_task_updates` would return any. It leaves them unread."""


class BaseBackgroundTaskDetailsStore(ABC):
    """Where a :class:`~opendatasci.tasks.manager.BackgroundTaskManager` keeps
    the details of its tasks: their records, monitors and updates, and the
    results of those that finished."""

    max_activity_bytes: ClassVar[int | None] = None
    """Total size the activity entries of one record may take, if bounded."""

    @abstractmethod
    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        """The record of *task_id*, or ``None`` if unknown."""

    @abstractmethod
    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        """Every record kept, oldest first."""

    @abstractmethod
    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        """Insert or overwrite *record*, keyed by ``record.task_id``."""

    @abstractmethod
    async def list_monitors(self, task_id: UUID) -> dict[UUID, str]:
        """``{monitor_id: pattern}`` for each monitor of *task_id*; empty if none."""

    @abstractmethod
    async def add_monitor(self, task_id: UUID, monitor_id: UUID, pattern: str) -> None:
        """Keep a monitor for *pattern* on *task_id*."""

    @abstractmethod
    async def remove_monitor(self, task_id: UUID, monitor_id: UUID) -> bool:
        """Remove a monitor; ``False`` if it was already gone (someone else fired it)."""

    @abstractmethod
    async def store_update(self, update: BackgroundTaskUpdate) -> None:
        """Keep *update* for other readers, if this store keeps updates."""

    @abstractmethod
    async def publish_result(self, record: BackgroundTaskRecord) -> None:
        """Publish a completed task's result somewhere durable, if this store publishes them."""


def merge_task_updates(updates: list[BackgroundTaskUpdate]) -> TaskMessage:
    """Render a same-``task_id`` group of updates as a single :class:`TaskMessage`.

    A singleton group renders identically to that update's own
    :meth:`BackgroundTaskUpdate.to_message`; a larger group concatenates each
    update's content blocks in order, so multiple events for one task
    collapse into one turn-context entry instead of one message per event.
    """
    messages = [update.to_message() for update in updates]
    if len(messages) == 1:
        return messages[0]
    content = [block for message in messages for block in message.content]
    return TaskMessage(content=content, created_at=messages[-1].created_at)
