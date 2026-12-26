"""The desktop's store of background task details, kept in memory."""

import asyncio
import logging
from pathlib import Path
from typing import override
from uuid import UUID

from opendatasci._utils.fs_utils import WORKER_OUTPUTS_DIR, session_temp_dir
from opendatasci.tasks.base import (
    BackgroundTaskRecord,
    BackgroundTaskUpdate,
    BaseBackgroundTaskDetailsStore,
)

__all__ = ["DesktopBackgroundTaskDetailsStore", "worker_outputs_dir"]

logger = logging.getLogger(__name__)

_MAX_RECORDS = 128


def worker_outputs_dir(session_id: str) -> Path:
    """Where the desktop agent of a session publishes finished tasks' results.
    They are only a record of this run, so they live in the session's temp
    folder, not the workspace."""
    return session_temp_dir(session_id) / WORKER_OUTPUTS_DIR


class DesktopBackgroundTaskDetailsStore(BaseBackgroundTaskDetailsStore):
    """Keeps the details of tasks in this process's memory, for as long as the
    store lives (i.e. the agent's session), so finished tasks can still be
    looked up: up to a fixed number of the most recent (oldest dropped first).
    Updates are kept nowhere but the manager's inbox.

    Args:
        output_root: Where each completed task's result is published, as
            ``<output_root>/<task_id>.md``; nowhere if omitted.
    """

    def __init__(self, output_root: Path | None = None) -> None:
        self._records: dict[UUID, BackgroundTaskRecord] = {}
        self._monitors: dict[UUID, dict[UUID, str]] = {}
        self._output_root = output_root

    @override
    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        return self._records.get(task_id)

    @override
    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        return sorted(self._records.values(), key=lambda record: record.created_at)

    @override
    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        if record.task_id not in self._records and len(self._records) >= _MAX_RECORDS:
            del self._records[next(iter(self._records))]
        self._records[record.task_id] = record

    @override
    async def list_monitors(self, task_id: UUID) -> dict[UUID, str]:
        return dict(self._monitors.get(task_id, {}))

    @override
    async def add_monitor(self, task_id: UUID, monitor_id: UUID, pattern: str) -> None:
        self._monitors.setdefault(task_id, {})[monitor_id] = pattern

    @override
    async def remove_monitor(self, task_id: UUID, monitor_id: UUID) -> bool:
        task_monitors = self._monitors.get(task_id, {})
        removed = task_monitors.pop(monitor_id, None) is not None
        if not task_monitors:
            self._monitors.pop(task_id, None)
        return removed

    @override
    async def store_update(self, update: BackgroundTaskUpdate) -> None:
        pass

    @override
    async def publish_result(self, record: BackgroundTaskRecord) -> None:
        if self._output_root is None:
            return
        output_path = self._output_root / f"{record.task_id}.md"
        content = record.to_markdown()

        def write() -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")

        await asyncio.to_thread(write)
