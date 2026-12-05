"""DynamoDB-backed context store for stateless, multi-tenant deployments.

Requires the ``aws`` extra (``boto3``).
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, AsyncGenerator, Self

import boto3

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci.context import okf
from opendatasci.context.base import BaseContextStore
from opendatasci.context.plans import Plan
from opendatasci.workspace.base import BaseWorkspace

_NOTES = "notes"
_PROFILE = "profile"


def create_table(client: Any, table_name: str) -> None:
    """Create a table with the schema :class:`DynamoDBContextStore` expects.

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


class DynamoDBContextStore(BaseContextStore):
    """Context store that keeps dataset knowledge and plans in a DynamoDB table.

    Datasets are resolved through *workspace*: a dataset is keyed by
    ``await workspace.get_version(path)``, and its workspace-relative POSIX
    path is the OKF ``resource`` and the resolved path handed to profiling
    code (which runs with the workspace as its working directory).

    Items (see :func:`create_table` for the table schema)::

        pk = "<tenant_id>#dataset#<hash>"   sk = "notes" | "profile"
            document = OKF Markdown (frontmatter + body), as LocalContextStore writes
        pk = "<tenant_id>#plan#<session_id>"  sk = "<created_at>"
            content, created_at   # only the newest plan is kept

    Partitioning by tenant keeps tenants apart even for identical datasets.
    A DynamoDB item is limited to 400 KB, which bounds the size of one
    dataset's notes or profile card.

    Args:
        table_name: Name of the DynamoDB table.
        tenant_id: Tenant that owns the stored knowledge.
        workspace: Workspace the dataset paths are relative to.
        client: A boto3 DynamoDB client; one is created when omitted.
    """

    def __init__(
        self,
        *,
        table_name: str,
        tenant_id: str,
        workspace: BaseWorkspace,
        client: Any | None = None,
    ) -> None:
        self._table_name = table_name
        self._tenant_id = tenant_id
        self._workspace = workspace
        self._client = client if client is not None else boto3.client("dynamodb")

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[Self, None]:
        yield self

    # ── Datasets ─────────────────────────────────────────────────────────────

    async def read_dataset_info(self, dataset_path: str) -> str:
        path, hash_hex = await self._resolve(dataset_path)
        notes = await self._read_concept(hash_hex, _NOTES)
        if notes is None:
            text = f"# DATASET NOTES: {PurePosixPath(path).name}\n\n_No notes recorded yet._\n"
        else:
            text = _with_notices("# DATASET NOTES", notes)

        profile = await self._read_concept(hash_hex, _PROFILE)
        if profile is not None:
            return _with_notices("# DATASET PROFILING", profile).rstrip() + "\n\n---\n\n" + text
        return text

    async def update_dataset_info(self, dataset_path: str, update: str, merge: bool = True) -> str:
        path, hash_hex = await self._resolve(dataset_path)
        existing = await self._read_concept(hash_hex, _NOTES) if merge else None
        if existing and existing[1].strip():
            content = existing[1].rstrip() + "\n\n" + update.strip() + "\n"
        else:
            content = update.strip() + "\n"
        name = PurePosixPath(path).name
        await self._save_concept(
            path, hash_hex, _NOTES, okf.NOTES_TYPE, f"Notes on {name}", content
        )
        return f"dynamodb://{self._table_name}/{self._dataset_pk(hash_hex)}/{_NOTES}"

    async def get_profile_info(self, dataset_path: str) -> tuple[str, str, str | None]:
        path, hash_hex = await self._resolve(dataset_path)
        profile = await self._read_concept(hash_hex, _PROFILE)
        return path, hash_hex, profile[1] if profile else None

    async def save_dataset_profile(self, dataset_path: str, hash_hex: str, content: str) -> None:
        name = PurePosixPath(dataset_path).name
        await self._save_concept(
            dataset_path, hash_hex, _PROFILE, okf.PROFILE_TYPE, f"Profile of {name}", content
        )

    async def _resolve(self, dataset_path: str) -> tuple[str, str]:
        path = PurePosixPath(dataset_path).as_posix()
        return path, await self._workspace.get_version(path)

    def _dataset_pk(self, hash_hex: str) -> str:
        return f"{self._tenant_id}#dataset#{hash_hex}"

    async def _read_concept(self, hash_hex: str, sk: str) -> tuple[dict[str, Any], str] | None:
        response = await asyncio.to_thread(
            self._client.get_item,
            TableName=self._table_name,
            Key={"pk": {"S": self._dataset_pk(hash_hex)}, "sk": {"S": sk}},
            ConsistentRead=True,
        )
        item = response.get("Item")
        return split_frontmatter(item["document"]["S"]) if item else None

    async def _save_concept(
        self, resource: str, hash_hex: str, sk: str, type: str, title: str, body: str
    ) -> None:
        existing = await self._read_concept(hash_hex, sk)
        meta = okf.concept(
            existing[0] if existing else {},
            type=type,
            title=title,
            resource=resource,
            content_hash=hash_hex,
            now=datetime.now(timezone.utc),
        )
        await asyncio.to_thread(
            self._client.put_item,
            TableName=self._table_name,
            Item={
                "pk": {"S": self._dataset_pk(hash_hex)},
                "sk": {"S": sk},
                "document": {"S": join_frontmatter(meta, body)},
            },
        )

    # ── Plans ────────────────────────────────────────────────────────────────

    async def get_current_plan(self, session_id: str) -> Plan | None:
        items = await self._plan_items(session_id, newest_only=True)
        if not items:
            return None
        item = items[0]
        return Plan(content=item["content"]["S"], metadata={"created_at": item["created_at"]["S"]})

    async def save_plan(self, session_id: str, content: str) -> None:
        created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        await asyncio.to_thread(
            self._client.put_item,
            TableName=self._table_name,
            Item={
                "pk": {"S": self._plan_pk(session_id)},
                "sk": {"S": created_at},
                "content": {"S": content},
                "created_at": {"S": created_at},
            },
        )
        for item in await self._plan_items(session_id):
            if item["sk"]["S"] < created_at:
                await self._delete(item)

    async def clear_plans(self, session_id: str) -> None:
        for item in await self._plan_items(session_id):
            await self._delete(item)

    def _plan_pk(self, session_id: str) -> str:
        return f"{self._tenant_id}#plan#{session_id}"

    async def _plan_items(self, session_id: str, newest_only: bool = False) -> list[dict[str, Any]]:
        query: dict[str, Any] = {
            "TableName": self._table_name,
            "KeyConditionExpression": "pk = :pk",
            "ExpressionAttributeValues": {":pk": {"S": self._plan_pk(session_id)}},
            "ScanIndexForward": False,
            "ConsistentRead": True,
        }
        if newest_only:
            query["Limit"] = 1
        response = await asyncio.to_thread(self._client.query, **query)
        items: list[dict[str, Any]] = response["Items"]
        return items

    async def _delete(self, item: dict[str, Any]) -> None:
        await asyncio.to_thread(
            self._client.delete_item,
            TableName=self._table_name,
            Key={"pk": item["pk"], "sk": item["sk"]},
        )


def _with_notices(header: str, concept: tuple[dict[str, Any], str]) -> str:
    meta, body = concept
    found = okf.notices(meta, datetime.now(timezone.utc))
    status = f"> **Status:** {'; '.join(found)}\n\n" if found else ""
    return f"{header}\n\n{status}{body}"
