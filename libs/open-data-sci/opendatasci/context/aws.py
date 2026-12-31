"""DynamoDB-backed context store for stateless, multi-tenant deployments.

Requires the ``aws`` extra (``boto3``).
"""

from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import Any, AsyncGenerator, Self

from opendatasci._utils.aws_utils import aws_call, aws_client
from opendatasci._utils.dynamodb_utils import create_table as create_table
from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci.context.base import BaseContextStore, Concept, ConceptKind
from opendatasci.workspace.base import BaseWorkspace

__all__ = ["DynamoDBContextStore", "create_table"]


class DynamoDBContextStore(BaseContextStore):
    """What agents know about a tenant's datasets, in a DynamoDB table.

    Args:
        table_name: The table: see :func:`create_table`.
        tenant_id: The tenant.
        workspace: The workspace the datasets are in.
        client: A boto3 DynamoDB client. One with the default credentials when omitted.
    """

    # Items: pk = "<tenant_id>#dataset#<hash>", sk = "notes" | "profile", and
    # document = OKF Markdown, as DesktopContextStore writes. The hash is the
    # workspace's version of the dataset; its path in the workspace is the OKF resource.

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
        self._client = client if client is not None else aws_client("dynamodb")

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[Self, None]:
        yield self

    # ── Dataset storage ──────────────────────────────────────────────────────

    async def _resolve(self, dataset_path: str) -> tuple[str, str]:
        path = PurePosixPath(dataset_path).as_posix()
        return path, await self._workspace.get_version(path)

    def _resource(self, path: str) -> str:
        return path

    def _dataset_pk(self, hash_hex: str) -> str:
        return f"{self._tenant_id}#dataset#{hash_hex}"

    async def _read_concept(self, hash_hex: str, kind: ConceptKind) -> Concept | None:
        response = await aws_call(
            self._client.get_item,
            TableName=self._table_name,
            Key={"pk": {"S": self._dataset_pk(hash_hex)}, "sk": {"S": kind}},
            ConsistentRead=True,
        )
        item = response.get("Item")
        return split_frontmatter(item["document"]["S"]) if item else None

    async def _write_concept(
        self, hash_hex: str, kind: ConceptKind, meta: dict[str, Any], body: str
    ) -> str:
        await aws_call(
            self._client.put_item,
            TableName=self._table_name,
            Item={
                "pk": {"S": self._dataset_pk(hash_hex)},
                "sk": {"S": kind},
                "document": {"S": join_frontmatter(meta, body)},
            },
        )
        return f"dynamodb://{self._table_name}/{self._dataset_pk(hash_hex)}/{kind}"

    # ── Helpers ──────────────────────────────────────────────────────────────

    async def _delete(self, item: dict[str, Any]) -> None:
        await aws_call(
            self._client.delete_item,
            TableName=self._table_name,
            Key={"pk": item["pk"], "sk": item["sk"]},
        )
