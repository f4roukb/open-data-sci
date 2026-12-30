"""What every :class:`BaseBackgroundTaskDetailsStore` must do, checked on each one."""

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import boto3
import pytest
from moto import mock_aws

from opendatasci.tasks.aws import DynamoDBBackgroundTaskDetailsStore, create_table
from opendatasci.tasks.base import (
    BackgroundTaskRecord,
    BackgroundTaskStatus,
    BackgroundTaskUpdate,
    BackgroundTaskUpdateKind,
    BaseBackgroundTaskDetailsStore,
)
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager

_TABLE = "tasks"
_BUCKET = "outputs"


def _record(task_id: UUID | None = None, **fields: Any) -> BackgroundTaskRecord:
    return BackgroundTaskRecord(
        task_id=task_id or uuid4(),
        summary="s",
        status=fields.pop("status", BackgroundTaskStatus.RUNNING),
        **fields,
    )


@pytest.fixture(params=["desktop", "dynamodb"])
async def store(
    request: pytest.FixtureRequest, tmp_path: Path
) -> AsyncIterator[BaseBackgroundTaskDetailsStore]:
    if request.param == "desktop":
        yield DesktopBackgroundTaskDetailsStore()
        return
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        create_table(client, _TABLE)
        yield DynamoDBBackgroundTaskDetailsStore(
            table_name=_TABLE, tenant_id="t1", session_id="s1", client=client
        )


class TestRecords:
    async def test_an_unknown_task_has_no_record(
        self, store: BaseBackgroundTaskDetailsStore
    ) -> None:
        assert await store.get_task(uuid4()) is None
        assert await store.list_tasks() == []

    async def test_upsert_inserts_then_overwrites(
        self, store: BaseBackgroundTaskDetailsStore
    ) -> None:
        record = _record()
        await store.upsert_record(record)
        done = record.model_copy(update={"status": BackgroundTaskStatus.COMPLETED})
        await store.upsert_record(done)
        assert await store.get_task(record.task_id) == done
        assert await store.list_tasks() == [done]

    async def test_lists_records_oldest_first(self, store: BaseBackgroundTaskDetailsStore) -> None:
        old, new = _record(created_at=1.0), _record(created_at=2.0)
        await store.upsert_record(new)
        await store.upsert_record(old)
        assert [r.task_id for r in await store.list_tasks()] == [old.task_id, new.task_id]


class TestMonitors:
    async def test_adds_lists_and_removes_monitors(
        self, store: BaseBackgroundTaskDetailsStore
    ) -> None:
        task_id, other = uuid4(), uuid4()
        a, b = uuid4(), uuid4()
        await store.add_monitor(task_id, a, "a")
        await store.add_monitor(task_id, b, "b")
        await store.add_monitor(other, uuid4(), "c")
        assert await store.list_monitors(task_id) == {a: "a", b: "b"}
        assert await store.remove_monitor(task_id, a) is True
        assert await store.list_monitors(task_id) == {b: "b"}

    async def test_removing_a_monitor_twice_reports_it_gone(
        self, store: BaseBackgroundTaskDetailsStore
    ) -> None:
        task_id, monitor_id = uuid4(), uuid4()
        await store.add_monitor(task_id, monitor_id, "a")
        assert await store.remove_monitor(task_id, monitor_id) is True
        assert await store.remove_monitor(task_id, monitor_id) is False
        assert await store.list_monitors(task_id) == {}


async def test_keeps_updates_and_results_without_failing(
    store: BaseBackgroundTaskDetailsStore,
) -> None:
    record = _record(status=BackgroundTaskStatus.COMPLETED, result="r", finished_at=1.0)
    await store.store_update(
        BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=record.task_id,
            kind=BackgroundTaskUpdateKind.COMPLETED,
            summary="s",
        )
    )
    await store.publish_result(record)


async def test_the_manager_keeps_its_tasks_in_the_given_store(
    store: BaseBackgroundTaskDetailsStore,
) -> None:
    manager = BackgroundTaskManager(store)

    async def work(task_id: UUID) -> str:
        return "done"

    task_id = await manager.submit_task(work, summary="s")
    await manager._tasks[task_id]
    record = await store.get_task(task_id)
    assert record is not None
    assert record.status is BackgroundTaskStatus.COMPLETED
    assert record.result == "done"
