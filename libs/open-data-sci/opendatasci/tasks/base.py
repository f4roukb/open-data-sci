"""Abstract interface for managing background tasks."""

import asyncio
import logging
import re
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import StrEnum, auto
from typing import Any, AsyncIterator, Awaitable, Callable, ClassVar
from uuid import UUID, uuid4

from pydantic import Field

from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci._utils.pydantic_utils import MutableStrictBaseModel
from opendatasci.inboxes.base import BaseInbox, MemoryInbox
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
    """Lifecycle state of a background task: running, then one terminal state."""

    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class RunMode(StrEnum):
    """Whether a tool that supports background execution waits for its result
    (foreground) or schedules it against a :class:`BaseBackgroundTaskManager`
    and returns immediately (background). Shared by every tool with this
    choice (``task``, ``execute``) so they present one consistent
    vocabulary to the model rather than each defining their own enum."""

    FOREGROUND = auto()
    BACKGROUND = auto()


class BackgroundTaskUpdateKind(StrEnum):
    """What a :class:`BackgroundTaskUpdate` reports: a monitor match or a finished task."""

    PROGRESS = auto()
    COMPLETED = auto()


class BackgroundTaskRecord(MutableStrictBaseModel):
    """Point-in-time snapshot of a background task's lifecycle."""

    task_id: UUID
    summary: str
    status: BackgroundTaskStatus
    result: Any = None
    error: str | None = None
    activity: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    finished_at: float | None = None

    def to_markdown(self) -> str:
        """Render this finished task as the Markdown document its result is published as."""
        return (
            f"# {self.summary}\n\ntask_id: {self.task_id}\nstatus: {self.status.value}\n\n"
            f"## Result\n\n{self.result}\n"
        )

    def to_update_message(self) -> TaskMessage:
        """Render this finished background task as the content fed to the model."""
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
    """One event pushed against a background task — a completion today, other kinds later.

    Fields below the ``kind`` line are kind-specific: ``status``, ``result``,
    and ``error`` are populated for :attr:`BackgroundTaskUpdateKind.COMPLETED`;
    ``monitor_id``, ``pattern``, and ``matched_texts`` are populated for
    :attr:`BackgroundTaskUpdateKind.PROGRESS` (a monitor's regex matching a
    running task's activity — the only non-terminal update kind today).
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
        """Render this update as the content fed to the model, dispatching on kind."""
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
    """Doorbell notification: an update was recorded against a task."""

    task_id: UUID
    update_id: UUID


class BaseBackgroundTaskManager(ABC):
    """Registers and tracks background tasks: submit, check on, cancel.

    Submitted work runs as asyncio tasks in this process. Updates wait for
    :meth:`pull_task_updates` in *updates_inbox*; its listeners
    (:meth:`listen_task_updates`) hear of them in-process. Subclasses decide
    where task records and monitors are stored, by implementing the abstract
    methods.

    Args:
        updates_inbox: Where updates wait to be pulled; by default in this
            process's memory, lost with it.
    """

    _max_activity_bytes: ClassVar[int | None] = None
    """Total size the activity entries of one record may take, if bounded."""

    def __init__(self, updates_inbox: BaseInbox[BackgroundTaskUpdate] | None = None) -> None:
        self._tasks: dict[UUID, asyncio.Task[Any]] = {}
        self._updates_inbox: BaseInbox[BackgroundTaskUpdate] = updates_inbox or MemoryInbox()
        self._update_event_queue: asyncio.Queue[BackgroundTaskUpdateEvent] = asyncio.Queue()
        # Serialises this process's read-modify-write of task records so a
        # completion never overwrites activity pushed concurrently.
        self._record_lock = asyncio.Lock()

    async def submit_task(self, work: Callable[[UUID], Awaitable[Any]], summary: str) -> UUID:
        """Create a :class:`BackgroundTaskRecord`, schedule *work* to run against it, and return its ID.

        The record is created and stored before *work* starts; *work* only
        receives the ``task_id``, not the record itself. There is no method
        here for mutating a task's state from outside: a task manager
        exposes reading tasks, not writing to them.
        """
        task_id = uuid4()
        initial = BackgroundTaskRecord(
            task_id=task_id, summary=summary, status=BackgroundTaskStatus.RUNNING
        )
        await self.upsert_record(initial)

        async def complete(**fields: Any) -> None:
            async with self._record_lock:
                current = await self.get_task(task_id) or initial
                record = current.model_copy(update={**fields, "finished_at": time.time()})
                await self.upsert_record(record)
            if record.status is BackgroundTaskStatus.COMPLETED:
                await self._publish_task_result(record)
            await self.record_task_update(
                task_id,
                BackgroundTaskUpdateKind.COMPLETED,
                summary=record.summary,
                status=record.status,
                result=record.result,
                error=record.error,
            )

        async def run() -> None:
            try:
                result = await work(task_id)
            except asyncio.CancelledError:
                await complete(status=BackgroundTaskStatus.CANCELLED)
                raise
            except Exception as exc:
                logger.exception("Background task %s (%s) failed", task_id, summary)
                await complete(status=BackgroundTaskStatus.FAILED, error=str(exc))
            else:
                await complete(status=BackgroundTaskStatus.COMPLETED, result=result)
            finally:
                for monitor_id in await self.list_task_monitors(task_id):
                    await self._remove_monitor(task_id, monitor_id)
                self._tasks.pop(task_id, None)

        self._tasks[task_id] = asyncio.create_task(run())
        return task_id

    async def cancel_task(self, task_id: UUID) -> bool:
        """Request cancellation of *task_id*. Returns ``False`` if unknown.

        Best-effort: only tasks running in this process can be cancelled.
        """
        if await self.get_task(task_id) is None:
            return False
        task = self._tasks.get(task_id)
        if task is not None:
            task.cancel()
        return True

    async def push_activity(self, task_id: UUID, entry: str) -> None:
        """Append one plain-text activity entry to *task_id*'s record.

        No-op (aside from logging) if *task_id* is unknown.
        """
        entry = truncate_activity(entry)
        async with self._record_lock:
            record = await self.get_task(task_id)
            if record is None:
                logger.warning("push_activity called with unknown task_id=%s", task_id)
                return

            # Monitors scan the truncated entry, bounding regex time.
            for monitor_id, pattern in (await self.list_task_monitors(task_id)).items():
                matches = [m.group(0) for m in re.finditer(pattern, entry)]
                # Fire-once: only whoever removes the monitor records the update,
                # carrying every match within this one entry.
                if not matches or not await self._remove_monitor(task_id, monitor_id):
                    continue
                await self.record_task_update(
                    task_id,
                    BackgroundTaskUpdateKind.PROGRESS,
                    summary=record.summary,
                    monitor_id=monitor_id,
                    pattern=pattern,
                    matched_texts=matches,
                )

            record.activity.append(entry)
            del record.activity[:-MAX_ACTIVITY_ENTRIES]
            if self._max_activity_bytes is not None:
                while sum(len(e.encode("utf-8")) for e in record.activity) > (
                    self._max_activity_bytes
                ):
                    record.activity.pop(0)
            await self.upsert_record(record)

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
        """Store a :class:`BackgroundTaskUpdate` against *task_id* and notify both delivery paths.

        Returns the new update's ``update_id``. This is the single write
        path both :meth:`listen_task_updates` (the doorbell) and
        :meth:`pull_task_updates` (the content buffer) are fed from — a
        completion is one *kind* of update, not a separate mechanism.
        """
        update = BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=task_id,
            kind=kind,
            summary=summary,
            status=status,
            result=result,
            error=error,
            monitor_id=monitor_id,
            pattern=pattern,
            matched_texts=matched_texts,
        )
        await self._store_update(update)
        await self._updates_inbox.write(update)
        self._update_event_queue.put_nowait(
            BackgroundTaskUpdateEvent(task_id=task_id, update_id=update.update_id)
        )
        return update.update_id

    async def monitor_task(self, task_id: UUID, regex_patterns: list[str]) -> list[UUID]:
        """Register one fire-once monitor per pattern in *regex_patterns* against *task_id*.

        Each activity entry (see :meth:`push_activity`) is checked against
        every monitor currently registered for its task; the first entry that
        matches records one :attr:`BackgroundTaskUpdateKind.PROGRESS` update
        via :meth:`record_task_update`, carrying every match found in that
        entry (not just the first), identifying which monitor fired — and
        that monitor is then removed, so it will not fire again. Register a
        new monitor (call this again) to keep watching after a match.

        If a monitor for a given pattern is already registered on *task_id*,
        registering the same pattern again does nothing — the existing
        monitor's ID is reused rather than creating a duplicate.

        Returns one monitor ID per pattern, in the same order as
        *regex_patterns* (a deduplicated pattern's existing ID is returned in
        its place). Two distinct monitors never share an ID — not on the same
        task, and not across different tasks with the same pattern. No-op
        (aside from logging), returning ``[]``, if *task_id* is unknown.
        Raises ``re.error`` before registering anything if any pattern in
        *regex_patterns* fails to compile.
        """
        if await self.get_task(task_id) is None:
            logger.warning("monitor_task called with unknown task_id=%s", task_id)
            return []
        for regex_pattern in regex_patterns:
            re.compile(regex_pattern)

        existing = {
            pattern: monitor_id
            for monitor_id, pattern in (await self.list_task_monitors(task_id)).items()
        }
        monitor_ids: list[UUID] = []
        for regex_pattern in regex_patterns:
            monitor_id = existing.get(regex_pattern)
            if monitor_id is None:
                monitor_id = uuid4()
                await self._add_monitor(task_id, monitor_id, regex_pattern)
                existing[regex_pattern] = monitor_id
            monitor_ids.append(monitor_id)
        return monitor_ids

    async def listen_task_updates(self) -> AsyncIterator[BackgroundTaskUpdateEvent]:
        """Yield a :class:`BackgroundTaskUpdateEvent` exactly once per recorded update.

        Blocks between updates — this is a push source, not a poll.
        Single-consumer by contract (one listener per manager instance/
        session): each update is delivered exactly once, so two concurrent
        consumers would race for updates rather than both seeing them.
        """
        while True:
            yield await self._update_event_queue.get()

    async def pull_task_updates(self) -> list[BackgroundTaskUpdate]:
        """Return and clear every update collected since the last call.

        Non-blocking: returns immediately, empty if nothing is pending.
        Independent of :meth:`listen_task_updates` — both observe the same
        underlying updates, but pulling one does not consume the other, so
        each can have its own consumer without racing.

        Assumes at most one caller pulls at a time; concurrent pullers
        would race for the same updates.
        """
        return await self._updates_inbox.read()

    async def has_task_updates(self) -> bool:
        """Non-blocking peek: ``True`` iff :meth:`pull_task_updates` would return non-empty."""
        return bool(await self._updates_inbox.read(drain=False))

    # ── Storage, implemented by each manager ────────────────────────────────

    @abstractmethod
    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        """Return the current record for *task_id*, or ``None`` if unknown."""
        ...

    @abstractmethod
    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        """Return records for all tasks currently tracked."""
        ...

    @abstractmethod
    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        """Insert or overwrite *record* wholesale, keyed by ``record.task_id``.

        Exposed publicly so a worker running independently of the manager
        (e.g. in a different process) can report its own state back by
        constructing a record and calling this directly.
        """
        ...

    @abstractmethod
    async def list_task_monitors(self, task_id: UUID) -> dict[UUID, str]:
        """Return ``{monitor_id: pattern}`` for every monitor currently active on *task_id*.

        Empty if *task_id* is unknown or has no active monitors.
        """
        ...

    @abstractmethod
    async def _add_monitor(self, task_id: UUID, monitor_id: UUID, pattern: str) -> None:
        """Store a monitor for *pattern* on *task_id*."""
        ...

    @abstractmethod
    async def _remove_monitor(self, task_id: UUID, monitor_id: UUID) -> bool:
        """Remove a monitor; ``False`` if it was already gone (someone else fired it)."""
        ...

    async def _publish_task_result(self, record: BackgroundTaskRecord) -> None:
        """Publish a completed task's result somewhere durable; by default nowhere."""

    async def _store_update(self, update: BackgroundTaskUpdate) -> None:
        """Persist *update* for other readers; by default it is only delivered in-process."""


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
