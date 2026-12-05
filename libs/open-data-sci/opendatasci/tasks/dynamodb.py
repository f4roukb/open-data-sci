"""Background task manager whose durable state lives in DynamoDB.

Submitted work still runs as asyncio tasks in this process, and the update
doorbell (:meth:`listen_task_updates`) and content buffer
(:meth:`pull_task_updates`) stay in-process and single-consumer. Task records
(incl. activity), updates, and monitors are stored in one DynamoDB table so
another process (an API endpoint, an out-of-process worker calling
:meth:`upsert_record`) can read and report task state.

Table schema (see :func:`create_table`), one partition per tenant + session::

    pk = "{tenant_id}#{session_id}"
    sk = "task#{task_id}"                          data = BackgroundTaskRecord JSON
         "update#{iso_utc_ts}#{update_id}"         data = BackgroundTaskUpdate JSON
         "monitor#{task_id}#{monitor_id}"          data = regex pattern

Requires the ``aws`` extra (``boto3``).
"""

import asyncio
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable
from uuid import UUID, uuid4

import boto3

from opendatasci.tasks.base import (
    BackgroundTaskManagerBase,
    BackgroundTaskRecord,
    BackgroundTaskStatus,
    BackgroundTaskUpdate,
    BackgroundTaskUpdateEvent,
    BackgroundTaskUpdateKind,
)

logger = logging.getLogger(__name__)

_MAX_ACTIVITY_ENTRIES = 200
_MAX_ACTIVITY_ENTRY_LEN = 32768
# DynamoDB items are capped at 400 KB; keep activity well under that so the
# rest of the record (summary, result, error) still fits.
_MAX_ACTIVITY_BYTES = 256 * 1024


def create_table(client: Any, table_name: str) -> None:
    """Create the task table (``pk`` hash key + ``sk`` range key, both strings, on-demand billing)."""
    client.create_table(
        TableName=table_name,
        KeySchema=[
            {"AttributeName": "pk", "KeyType": "HASH"},
            {"AttributeName": "sk", "KeyType": "RANGE"},
        ],
        AttributeDefinitions=[
            {"AttributeName": "pk", "AttributeType": "S"},
            {"AttributeName": "sk", "AttributeType": "S"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )
    client.get_waiter("table_exists").wait(TableName=table_name)


class DynamoDBBackgroundTaskManager(BackgroundTaskManagerBase):
    """Runs submitted work as asyncio tasks; persists task state to DynamoDB.

    Completed results are also written to S3 as markdown under
    ``tenant={tenant_id}/year=YYYY/month=MM/day=DD/{task_id}.md`` when
    *outputs_bucket* is given.
    """

    def __init__(
        self,
        *,
        table_name: str,
        tenant_id: str,
        session_id: str,
        client: Any | None = None,
        outputs_bucket: str | None = None,
        s3_client: Any | None = None,
    ) -> None:
        self._table_name = table_name
        self._tenant_id = tenant_id
        self._pk = f"{tenant_id}#{session_id}"
        self._client = client if client is not None else boto3.client("dynamodb")
        self._outputs_bucket = outputs_bucket
        if outputs_bucket is not None and s3_client is None:
            s3_client = boto3.client("s3")
        self._s3_client: Any = s3_client
        self._tasks: dict[UUID, asyncio.Task[Any]] = {}
        self._unpulled_updates: list[BackgroundTaskUpdate] = []
        self._update_event_queue: asyncio.Queue[BackgroundTaskUpdateEvent] = asyncio.Queue()
        # Serialises this process's read-modify-write of task records so a
        # completion never overwrites activity pushed concurrently.
        self._record_lock = asyncio.Lock()

    async def submit_task(self, work: Callable[[UUID], Awaitable[Any]], summary: str) -> UUID:
        task_id = uuid4()
        initial = BackgroundTaskRecord(
            task_id=task_id, summary=summary, status=BackgroundTaskStatus.RUNNING
        )
        await self.upsert_record(initial)

        async def _finish(**fields: Any) -> BackgroundTaskRecord:
            async with self._record_lock:
                current = await self.get_task(task_id) or initial
                record = current.model_copy(update={**fields, "finished_at": time.time()})
                await self.upsert_record(record)
                return record

        async def _run() -> None:
            try:
                result = await work(task_id)
            except asyncio.CancelledError:
                record = await _finish(status=BackgroundTaskStatus.CANCELLED)
                await self.record_task_update(
                    task_id,
                    BackgroundTaskUpdateKind.COMPLETED,
                    summary=record.summary,
                    status=record.status,
                )
                raise
            except Exception as exc:
                logger.exception("Background task %s (%s) failed", task_id, summary)
                record = await _finish(status=BackgroundTaskStatus.FAILED, error=str(exc))
                await self.record_task_update(
                    task_id,
                    BackgroundTaskUpdateKind.COMPLETED,
                    summary=record.summary,
                    status=record.status,
                    error=record.error,
                )
            else:
                record = await _finish(status=BackgroundTaskStatus.COMPLETED, result=result)
                await self._publish_task_result(record)
                await self.record_task_update(
                    task_id,
                    BackgroundTaskUpdateKind.COMPLETED,
                    summary=record.summary,
                    status=record.status,
                    result=record.result,
                )
            finally:
                for monitor_id in await self.list_task_monitors(task_id):
                    await self._delete_monitor(task_id, monitor_id)
                self._tasks.pop(task_id, None)

        self._tasks[task_id] = asyncio.create_task(_run())
        return task_id

    async def _publish_task_result(self, record: BackgroundTaskRecord) -> None:
        if self._outputs_bucket is None:
            return
        day = datetime.fromtimestamp(record.finished_at or time.time(), tz=timezone.utc)
        key = (
            f"tenant={self._tenant_id}/year={day:%Y}/month={day:%m}/day={day:%d}/"
            f"{record.task_id}.md"
        )
        content = (
            f"# {record.summary}\n\ntask_id: {record.task_id}\nstatus: {record.status.value}\n\n"
            f"## Result\n\n{record.result}\n"
        )
        await asyncio.to_thread(
            self._s3_client.put_object,
            Bucket=self._outputs_bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType="text/markdown",
        )

    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        response = await asyncio.to_thread(
            self._client.get_item,
            TableName=self._table_name,
            Key=self._key(f"task#{task_id}"),
            ConsistentRead=True,
        )
        item = response.get("Item")
        if item is None:
            return None
        return BackgroundTaskRecord.model_validate_json(item["data"]["S"])

    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        records = [
            BackgroundTaskRecord.model_validate_json(item["data"]["S"])
            for item in await self._query("task#")
        ]
        return sorted(records, key=lambda record: record.created_at)

    async def cancel_task(self, task_id: UUID) -> bool:
        if await self.get_task(task_id) is None:
            return False
        # Only tasks running in this process can be cancelled (best-effort).
        task = self._tasks.get(task_id)
        if task is not None:
            task.cancel()
        return True

    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        await self._put(f"task#{record.task_id}", record.model_dump_json(fallback=str))

    async def push_activity(self, task_id: UUID, entry: str) -> None:
        if len(entry) > _MAX_ACTIVITY_ENTRY_LEN:
            entry = entry[:_MAX_ACTIVITY_ENTRY_LEN] + "... (truncated)"

        async with self._record_lock:
            record = await self.get_task(task_id)
            if record is None:
                logger.warning("push_activity called with unknown task_id=%s", task_id)
                return

            # Monitors scan the truncated entry, bounding regex time.
            for monitor_id, pattern in (await self.list_task_monitors(task_id)).items():
                matches = [m.group(0) for m in re.finditer(pattern, entry)]
                # Fire-once: only whoever deletes the monitor records the update.
                if not matches or not await self._delete_monitor(task_id, monitor_id):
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
            del record.activity[:-_MAX_ACTIVITY_ENTRIES]
            while sum(len(e.encode("utf-8")) for e in record.activity) > _MAX_ACTIVITY_BYTES:
                record.activity.pop(0)
            await self.upsert_record(record)

    async def monitor_task(self, task_id: UUID, regex_patterns: list[str]) -> list[UUID]:
        if await self.get_task(task_id) is None:
            logger.warning("monitor_task called with unknown task_id=%s", task_id)
            return []
        # Validate every pattern before registering any.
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
                await self._put(f"monitor#{task_id}#{monitor_id}", regex_pattern)
                existing[regex_pattern] = monitor_id
            monitor_ids.append(monitor_id)
        return monitor_ids

    async def list_task_monitors(self, task_id: UUID) -> dict[UUID, str]:
        return {
            UUID(item["sk"]["S"].rsplit("#", 1)[1]): item["data"]["S"]
            for item in await self._query(f"monitor#{task_id}#")
        }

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
        created = datetime.fromtimestamp(update.created_at, tz=timezone.utc)
        await self._put(
            f"update#{created:%Y-%m-%dT%H:%M:%S.%fZ}#{update.update_id}",
            update.model_dump_json(fallback=str),
        )
        self._unpulled_updates.append(update)
        self._update_event_queue.put_nowait(
            BackgroundTaskUpdateEvent(task_id=task_id, update_id=update.update_id)
        )
        return update.update_id

    async def listen_task_updates(self) -> AsyncIterator[BackgroundTaskUpdateEvent]:
        while True:
            yield await self._update_event_queue.get()

    async def pull_task_updates(self) -> list[BackgroundTaskUpdate]:
        updates, self._unpulled_updates = self._unpulled_updates, []
        return updates

    def has_task_updates(self) -> bool:
        return bool(self._unpulled_updates)

    def _key(self, sk: str) -> dict[str, Any]:
        return {"pk": {"S": self._pk}, "sk": {"S": sk}}

    async def _put(self, sk: str, data: str) -> None:
        await asyncio.to_thread(
            self._client.put_item,
            TableName=self._table_name,
            Item={**self._key(sk), "data": {"S": data}},
        )

    async def _query(self, sk_prefix: str) -> list[dict[str, Any]]:
        def _run() -> list[dict[str, Any]]:
            pages = self._client.get_paginator("query").paginate(
                TableName=self._table_name,
                KeyConditionExpression="pk = :pk AND begins_with(sk, :prefix)",
                ExpressionAttributeValues={":pk": {"S": self._pk}, ":prefix": {"S": sk_prefix}},
                ConsistentRead=True,
            )
            return [item for page in pages for item in page["Items"]]

        return await asyncio.to_thread(_run)

    async def _delete_monitor(self, task_id: UUID, monitor_id: UUID) -> bool:
        """Delete a monitor; ``False`` if it was already gone (someone else fired it)."""
        try:
            await asyncio.to_thread(
                self._client.delete_item,
                TableName=self._table_name,
                Key=self._key(f"monitor#{task_id}#{monitor_id}"),
                ConditionExpression="attribute_exists(sk)",
            )
        except self._client.exceptions.ConditionalCheckFailedException:
            return False
        return True
