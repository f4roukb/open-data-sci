"""In-process background task manager backed by asyncio tasks."""

import asyncio
import logging
from pathlib import Path
from uuid import UUID

from opendatasci._utils.fs_utils import WORKER_OUTPUTS_DIR, session_temp_dir
from opendatasci.inboxes.base import BaseInbox
from opendatasci.tasks.base import (
    BackgroundTaskRecord,
    BackgroundTaskUpdate,
    BaseBackgroundTaskManager,
)

__all__ = ["DesktopBackgroundTaskManager", "worker_outputs_dir"]

logger = logging.getLogger(__name__)

_MAX_RECORDS = 128


def worker_outputs_dir(session_id: str) -> Path:
    """Where the desktop agent of a session publishes finished tasks' results.
    They are only a record of this run, so they live in the session's temp
    folder, not the workspace."""
    return session_temp_dir(session_id) / WORKER_OUTPUTS_DIR


class DesktopBackgroundTaskManager(BaseBackgroundTaskManager):
    """Runs submitted work as ``asyncio.tasks`` objects on the current event loop.

    Records are kept for the lifetime of this manager instance (i.e. for as long
    as the owning agent session is alive) so that ``get_task``/``list_tasks``
    remain answerable after a task finishes, up to a fixed number of most
    recent tasks (oldest evicted first).
    """

    def __init__(
        self,
        output_root: Path | None = None,
        *,
        updates_inbox: BaseInbox[BackgroundTaskUpdate] | None = None,
    ) -> None:
        super().__init__(updates_inbox)
        self._records: dict[UUID, BackgroundTaskRecord] = {}
        self._monitors: dict[UUID, dict[UUID, str]] = {}
        self._output_root = output_root

    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        return self._records.get(task_id)

    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        return list(self._records.values())

    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        if record.task_id not in self._records and len(self._records) >= _MAX_RECORDS:
            del self._records[next(iter(self._records))]
        self._records[record.task_id] = record

    async def list_task_monitors(self, task_id: UUID) -> dict[UUID, str]:
        return dict(self._monitors.get(task_id, {}))

    async def _add_monitor(self, task_id: UUID, monitor_id: UUID, pattern: str) -> None:
        self._monitors.setdefault(task_id, {})[monitor_id] = pattern

    async def _remove_monitor(self, task_id: UUID, monitor_id: UUID) -> bool:
        task_monitors = self._monitors.get(task_id, {})
        removed = task_monitors.pop(monitor_id, None) is not None
        if not task_monitors:
            self._monitors.pop(task_id, None)
        return removed

    async def _publish_task_result(self, record: BackgroundTaskRecord) -> None:
        if self._output_root is None:
            return
        output_path = self._output_root / f"{record.task_id}.md"
        content = record.to_markdown()

        def write() -> None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")

        await asyncio.to_thread(write)
