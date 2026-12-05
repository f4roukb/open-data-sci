"""DynamoDB-backed session manager for stateless, multi-tenant deployments.

Requires the ``aws`` extra (``boto3``).
"""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any

import boto3

from opendatasci.session.session_manager import BaseSessionManager


def create_table(client: Any, table_name: str) -> None:
    """Create a table with the schema :class:`DynamoDBSessionManager` expects.

    Partition key ``pk`` (string) and sort key ``sk`` (string), billed on
    demand.  Blocks until the table exists.
    """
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


class DynamoDBSessionManager(BaseSessionManager):
    """Session manager that keeps a session's threads in a DynamoDB table.

    Each thread is one item::

        pk          = "<tenant_id>#<session_id>"
        sk          = "<created_at>#<thread_id>"   # newest sorts last
        thread_id   = "<uuid>"
        created_at  = "<iso8601 UTC, microseconds>"

    Partitioning by tenant keeps tenants that reuse a session id apart.  No
    state is held in memory, so any number of stateless service instances can
    share the table.  See :func:`create_table` for the table schema.

    Args:
        table_name: Name of the DynamoDB table.
        tenant_id: Tenant that owns the session.
        session_id: Identifier of the session whose threads are managed.
        client: A boto3 DynamoDB client; one is created when omitted.
    """

    def __init__(
        self,
        *,
        table_name: str,
        tenant_id: str,
        session_id: str,
        client: Any | None = None,
    ) -> None:
        self._table_name = table_name
        self._pk = f"{tenant_id}#{session_id}"
        self._client = client if client is not None else boto3.client("dynamodb")

    async def get_or_create_thread(self) -> uuid.UUID:
        try:
            return await self.get_current_thread()
        except LookupError:
            return await self.create_thread()

    async def create_thread(self) -> uuid.UUID:
        thread_id = uuid.uuid4()
        created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        await asyncio.to_thread(
            self._client.put_item,
            TableName=self._table_name,
            Item={
                "pk": {"S": self._pk},
                "sk": {"S": f"{created_at}#{thread_id}"},
                "thread_id": {"S": str(thread_id)},
                "created_at": {"S": created_at},
            },
        )
        return thread_id

    async def get_current_thread(self) -> uuid.UUID:
        response = await asyncio.to_thread(
            self._client.query,
            TableName=self._table_name,
            KeyConditionExpression="pk = :pk",
            ExpressionAttributeValues={":pk": {"S": self._pk}},
            ScanIndexForward=False,
            Limit=1,
            ConsistentRead=True,
        )
        items = response["Items"]
        if not items:
            raise LookupError(f"Session {self._pk!r} has no threads yet")
        return uuid.UUID(items[0]["thread_id"]["S"])
