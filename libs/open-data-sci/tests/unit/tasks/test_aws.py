"""Unit tests for opendatasci.tasks.aws.DynamoDBBackgroundTaskManager (moto-backed)."""

import asyncio
import json
import re
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

import boto3
import pytest
from moto import mock_aws

from opendatasci.tasks.aws import (
    DynamoDBBackgroundTaskManager,
    create_table,
)
from opendatasci.tasks.base import (
    MAX_ACTIVITY_ENTRIES,
    MAX_ACTIVITY_ENTRY_LEN,
    BackgroundTaskRecord,
    BackgroundTaskStatus,
    BackgroundTaskUpdateKind,
)

_TABLE = "tasks"
_BUCKET = "outputs"
_REGION = "us-east-1"

ManagerFactory = Callable[..., DynamoDBBackgroundTaskManager]


@pytest.fixture
def aws() -> Iterator[dict[str, Any]]:
    with mock_aws():
        ddb = boto3.client("dynamodb", region_name=_REGION)
        s3 = boto3.client("s3", region_name=_REGION)
        create_table(ddb, _TABLE)
        s3.create_bucket(Bucket=_BUCKET)
        yield {"dynamodb": ddb, "s3": s3}


@pytest.fixture
def make_manager(aws: dict[str, Any]) -> ManagerFactory:
    def _make(**overrides: Any) -> DynamoDBBackgroundTaskManager:
        kwargs: dict[str, Any] = {
            "table_name": _TABLE,
            "tenant_id": "t1",
            "session_id": "s1",
            "client": aws["dynamodb"],
        }
        kwargs.update(overrides)
        return DynamoDBBackgroundTaskManager(**kwargs)

    return _make


@pytest.fixture
def manager(make_manager: ManagerFactory) -> DynamoDBBackgroundTaskManager:
    return make_manager()


async def _settle(manager: DynamoDBBackgroundTaskManager) -> None:
    """Wait until every submitted task has fully finished (incl. its bookkeeping)."""
    for _ in range(500):
        if not manager._tasks:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("background tasks did not settle")


async def _done(task_id: UUID) -> str:
    return "done"


async def _fails(task_id: UUID) -> str:
    raise RuntimeError("boom")


async def _running(manager: DynamoDBBackgroundTaskManager) -> UUID:
    """Submit a task that hangs until cancelled; return its ID once started."""
    started = asyncio.Event()

    async def _hangs(task_id: UUID) -> str:
        started.set()
        await asyncio.sleep(10)
        return "never"

    task_id = await manager.submit_task(_hangs, summary="s")
    await asyncio.wait_for(started.wait(), timeout=1)
    return task_id


def _record(task_id: UUID | None = None, **kwargs: Any) -> BackgroundTaskRecord:
    return BackgroundTaskRecord(
        task_id=task_id or uuid4(),
        summary=kwargs.pop("summary", "s"),
        status=kwargs.pop("status", BackgroundTaskStatus.RUNNING),
        **kwargs,
    )


class TestSubmitAndStatus:
    async def test_completed_task_reports_result(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = await manager.submit_task(_done, summary="s")
        await _settle(manager)

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.status == BackgroundTaskStatus.COMPLETED
        assert record.result == "done"
        assert record.error is None
        assert record.finished_at is not None

    async def test_failed_task_reports_error_not_raised(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = await manager.submit_task(_fails, summary="s")
        await _settle(manager)

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.status == BackgroundTaskStatus.FAILED
        assert record.error == "boom"

    async def test_running_task_reports_running_status(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = await _running(manager)

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.status == BackgroundTaskStatus.RUNNING
        await manager.cancel_task(task_id)
        await _settle(manager)

    async def test_unknown_task_id_returns_none(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        assert await manager.get_task(uuid4()) is None

    async def test_list_includes_all_submitted_tasks(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        assert await manager.list_tasks() == []
        id1 = await manager.submit_task(_done, summary="one")
        id2 = await manager.submit_task(_done, summary="two")
        await _settle(manager)

        assert {r.task_id for r in await manager.list_tasks()} == {id1, id2}

    async def test_non_json_result_is_stored_as_text(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        class _Opaque:
            def __str__(self) -> str:
                return "opaque"

        async def _work(task_id: UUID) -> object:
            return _Opaque()

        task_id = await manager.submit_task(_work, summary="s")
        await _settle(manager)

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.status == BackgroundTaskStatus.COMPLETED
        assert record.result == "opaque"


class TestCancel:
    async def test_cancel_running_task_marks_cancelled(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = await _running(manager)

        assert await manager.cancel_task(task_id) is True
        await _settle(manager)

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.status == BackgroundTaskStatus.CANCELLED

    async def test_cancel_unknown_task_id_returns_false(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        assert await manager.cancel_task(uuid4()) is False

    async def test_cancel_already_completed_task_still_returns_true(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = await manager.submit_task(_done, summary="s")
        await _settle(manager)

        assert await manager.cancel_task(task_id) is True
        record = await manager.get_task(task_id)
        assert record is not None
        assert record.status == BackgroundTaskStatus.COMPLETED


class TestPublishResult:
    async def test_completed_task_written_to_hive_prefixed_s3_key(
        self, make_manager: ManagerFactory, aws: dict[str, Any]
    ) -> None:
        manager = make_manager(outputs_bucket=_BUCKET, s3_client=aws["s3"])

        async def _work(task_id: UUID) -> str:
            return "the answer"

        task_id = await manager.submit_task(_work, summary="s")
        await _settle(manager)

        now = datetime.now(timezone.utc)
        key = f"tenant=t1/year={now:%Y}/month={now:%m}/day={now:%d}/{task_id}.md"
        body = aws["s3"].get_object(Bucket=_BUCKET, Key=key)["Body"].read().decode()
        assert "the answer" in body
        assert str(task_id) in body

    async def test_failed_task_not_published(
        self, make_manager: ManagerFactory, aws: dict[str, Any]
    ) -> None:
        manager = make_manager(outputs_bucket=_BUCKET, s3_client=aws["s3"])

        await manager.submit_task(_fails, summary="s")
        await _settle(manager)

        assert aws["s3"].list_objects_v2(Bucket=_BUCKET).get("KeyCount") == 0

    async def test_no_bucket_skips_publish(
        self, manager: DynamoDBBackgroundTaskManager, aws: dict[str, Any]
    ) -> None:
        await manager.submit_task(_done, summary="s")
        await _settle(manager)

        assert aws["s3"].list_objects_v2(Bucket=_BUCKET).get("KeyCount") == 0


class TestUpsertRecord:
    async def test_upsert_inserts_then_overwrites(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = uuid4()
        await manager.upsert_record(_record(task_id))
        await manager.upsert_record(_record(task_id, status=BackgroundTaskStatus.COMPLETED))

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.status == BackgroundTaskStatus.COMPLETED
        assert len(await manager.list_tasks()) == 1

    async def test_second_instance_reads_record_written_by_first(
        self, make_manager: ManagerFactory
    ) -> None:
        # Another process (e.g. an API endpoint, or an out-of-process worker
        # calling upsert_record) sees the same durable state.
        writer, reader = make_manager(), make_manager()
        record = _record(activity=["step 1"], result="partial")

        await writer.upsert_record(record)

        assert await reader.get_task(record.task_id) == record
        assert await reader.list_tasks() == [record]

    async def test_tenants_and_sessions_are_isolated(self, make_manager: ManagerFactory) -> None:
        mine = make_manager(tenant_id="t1", session_id="s1")
        other_tenant = make_manager(tenant_id="t2", session_id="s1")
        other_session = make_manager(tenant_id="t1", session_id="s2")
        record = _record()

        await mine.upsert_record(record)

        for other in (other_tenant, other_session):
            assert await other.get_task(record.task_id) is None
            assert await other.list_tasks() == []
            assert await other.cancel_task(record.task_id) is False
            assert await other.monitor_task(record.task_id, ["x"]) == []


class TestPushActivity:
    async def test_appends_activity_entry(self, manager: DynamoDBBackgroundTaskManager) -> None:
        task_id = await _running(manager)

        await manager.push_activity(task_id, "tool: execute\nresult: ok")

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.activity == ["tool: execute\nresult: ok"]
        await manager.cancel_task(task_id)
        await _settle(manager)

    async def test_activity_survives_task_completion(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        async def _work(task_id: UUID) -> str:
            await manager.push_activity(task_id, "working")
            return "done"

        task_id = await manager.submit_task(_work, summary="s")
        await _settle(manager)

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.activity == ["working"]
        assert record.status == BackgroundTaskStatus.COMPLETED

    async def test_unknown_task_id_is_a_noop(self, manager: DynamoDBBackgroundTaskManager) -> None:
        await manager.push_activity(uuid4(), "entry")
        assert await manager.list_tasks() == []

    async def test_caps_at_max_activity_entries(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = uuid4()
        await manager.upsert_record(_record(task_id))

        for i in range(MAX_ACTIVITY_ENTRIES + 5):
            await manager.push_activity(task_id, f"entry {i}")

        record = await manager.get_task(task_id)
        assert record is not None
        assert len(record.activity) == MAX_ACTIVITY_ENTRIES
        assert record.activity[0] == "entry 5"
        assert record.activity[-1] == f"entry {MAX_ACTIVITY_ENTRIES + 4}"

    async def test_drops_oldest_entries_to_fit_the_item_size_budget(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = uuid4()
        await manager.upsert_record(_record(task_id))
        big = "é" * MAX_ACTIVITY_ENTRY_LEN  # 2 bytes per char in UTF-8

        for i in range(20):
            await manager.push_activity(task_id, f"{i}:{big}")

        record = await manager.get_task(task_id)
        assert record is not None
        assert sum(len(e.encode()) for e in record.activity) <= 256 * 1024
        assert record.activity[-1].startswith("19:")
        assert record.activity[-1].endswith("... (truncated)")


class TestMonitorTask:
    async def test_matching_activity_produces_one_progress_update(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = await _running(manager)

        (monitor_id,) = await manager.monitor_task(task_id, [r"error: \d+"])
        await manager.push_activity(task_id, "error: 1 then error: 2")
        await manager.push_activity(task_id, "error: 3")

        updates = await manager.pull_task_updates()
        assert len(updates) == 1
        assert updates[0].kind == BackgroundTaskUpdateKind.PROGRESS
        assert updates[0].monitor_id == monitor_id
        assert updates[0].pattern == r"error: \d+"
        assert updates[0].matched_texts == ["error: 1", "error: 2"]
        assert await manager.list_task_monitors(task_id) == {}
        await manager.cancel_task(task_id)
        await _settle(manager)

    async def test_does_not_rematch_earlier_activity(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = await _running(manager)

        await manager.push_activity(task_id, "boom")
        await manager.monitor_task(task_id, ["boom"])
        await manager.push_activity(task_id, "quiet")

        assert await manager.has_task_updates() is False
        await manager.cancel_task(task_id)
        await _settle(manager)

    async def test_does_not_match_past_the_truncation_cutoff(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = uuid4()
        await manager.upsert_record(_record(task_id))
        await manager.monitor_task(task_id, ["needle"])

        await manager.push_activity(task_id, "x" * (MAX_ACTIVITY_ENTRY_LEN + 10) + "needle")

        assert await manager.has_task_updates() is False

    async def test_ids_are_distinct_and_dedup_is_per_task(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        id1, id2 = uuid4(), uuid4()
        await manager.upsert_record(_record(id1))
        await manager.upsert_record(_record(id2))

        a, b = await manager.monitor_task(id1, ["a", "b"])
        a_again, c = await manager.monitor_task(id1, ["a", "c"])
        (a_other,) = await manager.monitor_task(id2, ["a"])

        assert len({a, b, c, a_other}) == 4
        assert a_again == a
        assert await manager.list_task_monitors(id1) == {a: "a", b: "b", c: "c"}

    async def test_monitors_visible_to_another_instance(self, make_manager: ManagerFactory) -> None:
        first, second = make_manager(), make_manager()
        task_id = uuid4()
        await first.upsert_record(_record(task_id))

        (monitor_id,) = await first.monitor_task(task_id, ["a"])

        assert await second.list_task_monitors(task_id) == {monitor_id: "a"}

    async def test_unknown_task_id_is_a_noop(self, manager: DynamoDBBackgroundTaskManager) -> None:
        assert await manager.monitor_task(uuid4(), ["pattern"]) == []
        assert await manager.list_task_monitors(uuid4()) == {}

    async def test_invalid_pattern_raises_and_registers_nothing(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        task_id = uuid4()
        await manager.upsert_record(_record(task_id))

        with pytest.raises(re.error):
            await manager.monitor_task(task_id, ["valid", "(unclosed"])

        assert await manager.list_task_monitors(task_id) == {}

    @pytest.mark.parametrize("finish", ["complete", "fail", "cancel"])
    async def test_monitors_dropped_on_terminal_status(
        self, manager: DynamoDBBackgroundTaskManager, finish: str
    ) -> None:
        release = asyncio.Event()

        async def _gated(task_id: UUID) -> str:
            await release.wait()
            if finish == "fail":
                raise RuntimeError("boom")
            return "done"

        task_id = await manager.submit_task(_gated, summary="s")
        await manager.monitor_task(task_id, ["never matches"])

        if finish == "cancel":
            await manager.cancel_task(task_id)
        release.set()
        await _settle(manager)

        assert await manager.list_task_monitors(task_id) == {}


class TestTaskUpdates:
    async def test_completion_is_pulled_listened_and_persisted(
        self, manager: DynamoDBBackgroundTaskManager, aws: dict[str, Any]
    ) -> None:
        assert await manager.has_task_updates() is False
        task_id = await manager.submit_task(_done, summary="s")

        event = await asyncio.wait_for(manager.listen_task_updates().__anext__(), timeout=1)
        assert event.task_id == task_id
        await _settle(manager)

        assert await manager.has_task_updates() is True
        updates = await manager.pull_task_updates()
        assert [u.update_id for u in updates] == [event.update_id]
        assert updates[0].kind == BackgroundTaskUpdateKind.COMPLETED
        assert updates[0].status == BackgroundTaskStatus.COMPLETED
        assert updates[0].result == "done"
        assert await manager.has_task_updates() is False
        assert await manager.pull_task_updates() == []

        items = aws["dynamodb"].query(
            TableName=_TABLE,
            KeyConditionExpression="pk = :pk AND begins_with(sk, :prefix)",
            ExpressionAttributeValues={":pk": {"S": "t1#s1"}, ":prefix": {"S": "update#"}},
        )["Items"]
        assert len(items) == 1
        assert items[0]["sk"]["S"].endswith(f"#{event.update_id}")
        assert json.loads(items[0]["data"]["S"])["result"] == "done"

    async def test_failed_and_cancelled_tasks_are_also_updates(
        self, manager: DynamoDBBackgroundTaskManager
    ) -> None:
        await manager.submit_task(_fails, summary="s")
        hang_id = await _running(manager)
        await manager.cancel_task(hang_id)
        await _settle(manager)

        updates = await manager.pull_task_updates()
        assert {u.status for u in updates} == {
            BackgroundTaskStatus.FAILED,
            BackgroundTaskStatus.CANCELLED,
        }


async def test_its_updates_wait_in_the_given_inbox(make_manager: ManagerFactory) -> None:
    from opendatasci.inboxes import MemoryInbox
    from opendatasci.tasks.base import BackgroundTaskUpdate, BackgroundTaskUpdateKind

    inbox: MemoryInbox[BackgroundTaskUpdate] = MemoryInbox()
    manager = make_manager(updates_inbox=inbox)
    task_id = uuid4()
    await manager.record_task_update(task_id, BackgroundTaskUpdateKind.PROGRESS, "s")
    assert [u.task_id for u in await inbox.read()] == [task_id]
