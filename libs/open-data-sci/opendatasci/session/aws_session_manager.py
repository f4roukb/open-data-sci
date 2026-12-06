"""DynamoDB-backed session manager for stateless, multi-tenant deployments.

Requires the ``aws`` extra (``boto3``).
"""

import uuid
from datetime import datetime, timezone
from typing import Any

from opendatasci._utils.aws_utils import aws_call, aws_client
from opendatasci._utils.dynamodb_utils import create_table as create_table
from opendatasci.session.base import BaseSessionManager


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
        self._client = client if client is not None else aws_client("dynamodb")

    async def create_thread(self) -> uuid.UUID:
        thread_id = uuid.uuid4()
        created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        await aws_call(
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
        response = await aws_call(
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
