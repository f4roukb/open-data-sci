"""The background task manager, the same on the desktop and in the cloud."""

import asyncio
import logging
import re
import time
from typing import Any, AsyncIterator, Awaitable, Callable, override
from uuid import UUID, uuid4

from opendatasci.inboxes.base import BaseInbox, MemoryInbox
from opendatasci.tasks.base import (
    MAX_ACTIVITY_ENTRIES,
    BackgroundTaskRecord,
    BackgroundTaskStatus,
    BackgroundTaskUpdate,
    BackgroundTaskUpdateEvent,
    BackgroundTaskUpdateKind,
    BaseBackgroundTaskDetailsStore,
    BaseBackgroundTaskManager,
    truncate_activity,
)

__all__ = ["BackgroundTaskManager"]

logger = logging.getLogger(__name__)


class BackgroundTaskManager(BaseBackgroundTaskManager):
    """Runs submitted work as asyncio tasks in this process.

    Their records, monitors and updates are kept in *details_store*. Updates
    wait for :meth:`pull_task_updates` in *updates_inbox*; its listeners
    (:meth:`listen_task_updates`) hear of them in-process.

    Args:
        details_store: Where the tasks' details are kept, e.g.
            :class:`~opendatasci.tasks.desktop.DesktopBackgroundTaskDetailsStore`
            or :class:`~opendatasci.tasks.aws.DynamoDBBackgroundTaskDetailsStore`.
        updates_inbox: Where updates wait to be pulled; by default in this
            process's memory, lost with it.
    """

    def __init__(
        self,
        details_store: BaseBackgroundTaskDetailsStore,
        updates_inbox: BaseInbox[BackgroundTaskUpdate] | None = None,
    ) -> None:
        self._store = details_store
        self._updates_inbox: BaseInbox[BackgroundTaskUpdate] = updates_inbox or MemoryInbox()
        self._tasks: dict[UUID, asyncio.Task[Any]] = {}
        self._update_event_queue: asyncio.Queue[BackgroundTaskUpdateEvent] = asyncio.Queue()
        # Serialises this process's read-modify-write of task records so a
        # completion never overwrites activity pushed concurrently.
        self._record_lock = asyncio.Lock()

    @override
    async def submit_task(self, work: Callable[[UUID], Awaitable[Any]], summary: str) -> UUID:
        task_id = uuid4()
        initial = BackgroundTaskRecord(
            task_id=task_id, summary=summary, status=BackgroundTaskStatus.RUNNING
        )
        await self._store.upsert_record(initial)

        async def complete(**fields: Any) -> None:
            async with self._record_lock:
                current = await self._store.get_task(task_id) or initial
                record = current.model_copy(update={**fields, "finished_at": time.time()})
                await self._store.upsert_record(record)
            if record.status is BackgroundTaskStatus.COMPLETED:
                await self._store.publish_result(record)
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
                for monitor_id in await self._store.list_monitors(task_id):
                    await self._store.remove_monitor(task_id, monitor_id)
                self._tasks.pop(task_id, None)

        self._tasks[task_id] = asyncio.create_task(run())
        return task_id

    @override
    async def cancel_task(self, task_id: UUID) -> bool:
        if await self._store.get_task(task_id) is None:
            return False
        task = self._tasks.get(task_id)
        if task is not None:
            task.cancel()
        return True

    @override
    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        return await self._store.get_task(task_id)

    @override
    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        return await self._store.list_tasks()

    @override
    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        await self._store.upsert_record(record)

    @override
    async def push_activity(self, task_id: UUID, entry: str) -> None:
        entry = truncate_activity(entry)
        async with self._record_lock:
            record = await self._store.get_task(task_id)
            if record is None:
                logger.warning("push_activity called with unknown task_id=%s", task_id)
                return

            # Monitors scan the truncated entry, bounding regex time.
            for monitor_id, pattern in (await self._store.list_monitors(task_id)).items():
                matches = [m.group(0) for m in re.finditer(pattern, entry)]
                # Fire-once: only whoever removes the monitor records the update,
                # carrying every match within this one entry.
                if not matches or not await self._store.remove_monitor(task_id, monitor_id):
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
            max_bytes = self._store.max_activity_bytes
            if max_bytes is not None:
                while sum(len(e.encode("utf-8")) for e in record.activity) > max_bytes:
                    record.activity.pop(0)
            await self._store.upsert_record(record)

    @override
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
        await self._store.store_update(update)
        await self._updates_inbox.write(update)
        self._update_event_queue.put_nowait(
            BackgroundTaskUpdateEvent(task_id=task_id, update_id=update.update_id)
        )
        return update.update_id

    @override
    async def monitor_task(self, task_id: UUID, regex_patterns: list[str]) -> list[UUID]:
        if await self._store.get_task(task_id) is None:
            logger.warning("monitor_task called with unknown task_id=%s", task_id)
            return []
        for regex_pattern in regex_patterns:
            re.compile(regex_pattern)

        existing = {
            pattern: monitor_id
            for monitor_id, pattern in (await self._store.list_monitors(task_id)).items()
        }
        monitor_ids: list[UUID] = []
        for regex_pattern in regex_patterns:
            monitor_id = existing.get(regex_pattern)
            if monitor_id is None:
                monitor_id = uuid4()
                await self._store.add_monitor(task_id, monitor_id, regex_pattern)
                existing[regex_pattern] = monitor_id
            monitor_ids.append(monitor_id)
        return monitor_ids

    @override
    async def list_task_monitors(self, task_id: UUID) -> dict[UUID, str]:
        return await self._store.list_monitors(task_id)

    @override
    async def listen_task_updates(self) -> AsyncIterator[BackgroundTaskUpdateEvent]:
        while True:
            yield await self._update_event_queue.get()

    @override
    async def pull_task_updates(self) -> list[BackgroundTaskUpdate]:
        return await self._updates_inbox.read()

    @override
    async def has_task_updates(self) -> bool:
        return bool(await self._updates_inbox.read(drain=False))
