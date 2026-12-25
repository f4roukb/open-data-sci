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

import logging
import time
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from opendatasci._utils.aws_utils import aws_call, aws_client
from opendatasci._utils.dynamodb_utils import create_table as create_table
from opendatasci.inboxes.base import BaseInbox
from opendatasci.tasks.base import (
    BackgroundTaskRecord,
    BackgroundTaskUpdate,
    BaseBackgroundTaskManager,
)

__all__ = ["DynamoDBBackgroundTaskManager", "create_table"]

logger = logging.getLogger(__name__)

_TASK_PREFIX = "task#"
_UPDATE_PREFIX = "update#"
_MONITOR_PREFIX = "monitor#"


def _task_sk(task_id: UUID) -> str:
    return f"{_TASK_PREFIX}{task_id}"


def _monitors_sk_prefix(task_id: UUID) -> str:
    return f"{_MONITOR_PREFIX}{task_id}#"


def _monitor_sk(task_id: UUID, monitor_id: UUID) -> str:
    return f"{_monitors_sk_prefix(task_id)}{monitor_id}"


class DynamoDBBackgroundTaskManager(BaseBackgroundTaskManager):
    """Runs submitted work as asyncio tasks; persists task state to DynamoDB.

    Completed results are also written to S3 as markdown under
    ``tenant={tenant_id}/year=YYYY/month=MM/day=DD/{task_id}.md`` when
    *outputs_bucket* is given.
    """

    # DynamoDB items are capped at 400 KB; keep activity well under that so the
    # rest of the record (summary, result, error) still fits.
    _max_activity_bytes = 256 * 1024

    def __init__(
        self,
        *,
        table_name: str,
        tenant_id: str,
        session_id: str,
        client: Any | None = None,
        outputs_bucket: str | None = None,
        s3_client: Any | None = None,
        updates_inbox: BaseInbox[BackgroundTaskUpdate] | None = None,
    ) -> None:
        super().__init__(updates_inbox)
        self._table_name = table_name
        self._tenant_id = tenant_id
        self._pk = f"{tenant_id}#{session_id}"
        self._client = client if client is not None else aws_client("dynamodb")
        self._outputs_bucket = outputs_bucket
        if outputs_bucket is not None and s3_client is None:
            s3_client = aws_client("s3")
        self._s3_client: Any = s3_client

    async def _publish_task_result(self, record: BackgroundTaskRecord) -> None:
        if self._outputs_bucket is None:
            return
        day = datetime.fromtimestamp(record.finished_at or time.time(), tz=timezone.utc)
        key = (
            f"tenant={self._tenant_id}/year={day:%Y}/month={day:%m}/day={day:%d}/"
            f"{record.task_id}.md"
        )
        content = record.to_markdown()
        await aws_call(
            self._s3_client.put_object,
            Bucket=self._outputs_bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType="text/markdown",
        )

    async def get_task(self, task_id: UUID) -> BackgroundTaskRecord | None:
        response = await aws_call(
            self._client.get_item,
            TableName=self._table_name,
            Key=self._key(_task_sk(task_id)),
            ConsistentRead=True,
        )
        item = response.get("Item")
        if item is None:
            return None
        return BackgroundTaskRecord.model_validate_json(item["data"]["S"])

    async def list_tasks(self) -> list[BackgroundTaskRecord]:
        records = [
            BackgroundTaskRecord.model_validate_json(item["data"]["S"])
            for item in await self._query(_TASK_PREFIX)
        ]
        return sorted(records, key=lambda record: record.created_at)

    async def upsert_record(self, record: BackgroundTaskRecord) -> None:
        await self._put(_task_sk(record.task_id), record.model_dump_json(fallback=str))

    async def list_task_monitors(self, task_id: UUID) -> dict[UUID, str]:
        return {
            UUID(item["sk"]["S"].rsplit("#", 1)[1]): item["data"]["S"]
            for item in await self._query(_monitors_sk_prefix(task_id))
        }

    async def _add_monitor(self, task_id: UUID, monitor_id: UUID, pattern: str) -> None:
        await self._put(_monitor_sk(task_id, monitor_id), pattern)

    async def _store_update(self, update: BackgroundTaskUpdate) -> None:
        created = datetime.fromtimestamp(update.created_at, tz=timezone.utc)
        await self._put(
            f"{_UPDATE_PREFIX}{created:%Y-%m-%dT%H:%M:%S.%fZ}#{update.update_id}",
            update.model_dump_json(fallback=str),
        )

    def _key(self, sk: str) -> dict[str, Any]:
        return {"pk": {"S": self._pk}, "sk": {"S": sk}}

    async def _put(self, sk: str, data: str) -> None:
        await aws_call(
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

        return await aws_call(_run)

    async def _remove_monitor(self, task_id: UUID, monitor_id: UUID) -> bool:
        try:
            await aws_call(
                self._client.delete_item,
                TableName=self._table_name,
                Key=self._key(_monitor_sk(task_id, monitor_id)),
                ConditionExpression="attribute_exists(sk)",
            )
        except self._client.exceptions.ConditionalCheckFailedException:
            return False
        return True
