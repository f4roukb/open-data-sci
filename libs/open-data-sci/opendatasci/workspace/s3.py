"""S3Workspace — workspace stored in an S3 bucket (requires the ``aws`` extra)."""

import asyncio
import posixpath
from typing import Any, override

import boto3
import xxhash
from botocore.exceptions import ClientError

from opendatasci.workspace.base import (
    OPENDATASCI_DIRNAME,
    BaseWorkspace,
    WorkspaceConflictError,
    WorkspaceFile,
)

_MISSING = ("404", "NoSuchKey")
# NoSuchKey: S3 answers an If-Match write to a missing key with 404.
_CONFLICTS = ("PreconditionFailed", "ConditionalRequestConflict", "NoSuchKey")


def _code(error: ClientError) -> str:
    return str(error.response.get("Error", {}).get("Code", ""))


def _version(etag: str) -> str:
    """Return the ETag S3 reports (a quoted string) as a file version."""
    return etag.strip('"')


class S3Workspace(BaseWorkspace):
    """Workspace stored under ``s3://<bucket>/<tenant_id>/<workspace_id>/``.

    A file's version is its S3 ETag. Writes use S3 conditional requests
    (``If-None-Match`` / ``If-Match``), so concurrent writers cannot both win.

    Args:
        bucket: Bucket holding the workspace.
        tenant_id: Leading key segment isolating one tenant's data.
        workspace_id: Key segment identifying the workspace within the tenant.
        client: A boto3 S3 client; defaults to ``boto3.client("s3")``.
    """

    def __init__(
        self, *, bucket: str, tenant_id: str, workspace_id: str, client: Any | None = None
    ) -> None:
        self._bucket = bucket
        self._root = f"{tenant_id}/{workspace_id}/"
        self._client: Any = client if client is not None else boto3.client("s3")

    @override
    def get_reference(self) -> str:
        return f"s3://{self._bucket}/{self._root}"

    @override
    async def read_file(self, path: str) -> WorkspaceFile:
        key = self._key(path)
        try:
            response = await asyncio.to_thread(
                self._client.get_object, Bucket=self._bucket, Key=key
            )
            content = await asyncio.to_thread(response["Body"].read)
        except ClientError as e:
            if _code(e) in _MISSING:
                raise FileNotFoundError(f"'{path}' not found.") from e
            raise
        return WorkspaceFile(content=content, version=_version(response["ETag"]))

    @override
    async def get_version(self, path: str) -> str:
        key = self._key(path)
        if key != self._root:
            try:
                head = await asyncio.to_thread(
                    self._client.head_object, Bucket=self._bucket, Key=key
                )
                return _version(head["ETag"])
            except ClientError as e:
                if _code(e) not in _MISSING:
                    raise
        prefix = key.rstrip("/") + "/"
        entries = await asyncio.to_thread(self._list, prefix)
        if not entries:
            raise FileNotFoundError(f"'{path}' not found.")
        h = xxhash.xxh3_128()
        for relative, etag in sorted(entries):
            if not any(part.startswith(".") for part in relative.split("/")):
                h.update(f"{relative}\0{etag}\0".encode())
        return h.hexdigest()

    @override
    async def write_file(self, path: str, content: bytes, *, expected_version: str | None) -> str:
        key = self._key(path)
        condition = (
            {"IfNoneMatch": "*"}
            if expected_version is None
            else {"IfMatch": f'"{expected_version}"'}
        )
        try:
            response = await asyncio.to_thread(
                self._client.put_object, Bucket=self._bucket, Key=key, Body=content, **condition
            )
        except ClientError as e:
            if _code(e) in _CONFLICTS:
                raise WorkspaceConflictError(f"'{path}' has changed.") from e
            raise
        return _version(response["ETag"])

    def _key(self, path: str) -> str:
        norm = posixpath.normpath(path)
        if norm.startswith("/") or norm == ".." or norm.startswith("../"):
            raise PermissionError(f"'{path}' is outside the workspace.")
        if norm.split("/")[0] == OPENDATASCI_DIRNAME:
            raise PermissionError(f"'{path}' is internal OpenDataSci state.")
        return self._root if norm == "." else self._root + norm

    def _list(self, prefix: str) -> list[tuple[str, str]]:
        """Return ``(key relative to prefix, etag)`` for every object under *prefix*."""
        paginator = self._client.get_paginator("list_objects_v2")
        return [
            (obj["Key"][len(prefix) :], _version(obj["ETag"]))
            for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix)
            for obj in page.get("Contents", [])
        ]
