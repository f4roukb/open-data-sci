"""Unit tests for opendatasci.workspace.aws_workspace (S3Workspace, against moto)."""

from collections.abc import Iterator
from typing import Any

import boto3
import pytest
from botocore.stub import Stubber
from moto import mock_aws

from opendatasci.workspace import WorkspaceConflictError
from opendatasci.workspace.aws_workspace import S3Workspace

_BUCKET = "test-bucket"


@pytest.fixture
def client() -> Iterator[Any]:
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=_BUCKET)
        yield s3


@pytest.fixture
def workspace(client: Any) -> S3Workspace:
    return S3Workspace(bucket=_BUCKET, tenant_id="t1", workspace_id="w1", client=client)


def _put(client: Any, key: str, body: bytes) -> None:
    client.put_object(Bucket=_BUCKET, Key=key, Body=body)


def test_reference_is_tenant_scoped_uri(workspace: S3Workspace) -> None:
    assert workspace.get_reference() == f"s3://{_BUCKET}/t1/w1/"


def test_is_not_a_directory_on_this_machine(workspace: S3Workspace) -> None:
    assert workspace.local_directory is None


class TestReadFile:
    async def test_returns_content_and_etag(self, workspace: S3Workspace, client: Any) -> None:
        _put(client, "t1/w1/a.txt", b"hello")
        file = await workspace.read_file("a.txt")
        etag = client.head_object(Bucket=_BUCKET, Key="t1/w1/a.txt")["ETag"]
        assert file.content == b"hello"
        assert file.version == etag.strip('"')

    async def test_missing_file_raises(self, workspace: S3Workspace) -> None:
        with pytest.raises(FileNotFoundError):
            await workspace.read_file("missing.txt")

    async def test_other_tenant_is_invisible(self, workspace: S3Workspace, client: Any) -> None:
        _put(client, "t2/w1/a.txt", b"secret")
        with pytest.raises(FileNotFoundError):
            await workspace.read_file("a.txt")

    @pytest.mark.parametrize("path", ["../w2/a.txt", "sub/../../x", "/abs.txt", ".."])
    async def test_escaping_path_refused(self, workspace: S3Workspace, path: str) -> None:
        with pytest.raises(PermissionError, match="outside the workspace"):
            await workspace.read_file(path)

    @pytest.mark.parametrize("path", [".opendatasci/state.json", "sub/../.opendatasci/x"])
    async def test_internal_state_refused(self, workspace: S3Workspace, path: str) -> None:
        with pytest.raises(PermissionError, match="internal OpenDataSci state"):
            await workspace.read_file(path)


class TestWriteFile:
    async def test_create_then_read_back(self, workspace: S3Workspace) -> None:
        version = await workspace.write_file("dir/a.txt", b"one", expected_version=None)
        file = await workspace.read_file("dir/a.txt")
        assert file.content == b"one"
        assert file.version == version

    async def test_key_is_tenant_prefixed(self, workspace: S3Workspace, client: Any) -> None:
        await workspace.write_file("a.txt", b"x", expected_version=None)
        assert client.get_object(Bucket=_BUCKET, Key="t1/w1/a.txt")["Body"].read() == b"x"

    async def test_create_conflicts_when_file_exists(self, workspace: S3Workspace) -> None:
        await workspace.write_file("a.txt", b"one", expected_version=None)
        with pytest.raises(WorkspaceConflictError):
            await workspace.write_file("a.txt", b"two", expected_version=None)

    async def test_update_with_current_version(self, workspace: S3Workspace) -> None:
        v1 = await workspace.write_file("a.txt", b"one", expected_version=None)
        v2 = await workspace.write_file("a.txt", b"two", expected_version=v1)
        assert v2 != v1
        assert (await workspace.read_file("a.txt")).content == b"two"

    async def test_update_with_stale_version_conflicts(self, workspace: S3Workspace) -> None:
        v1 = await workspace.write_file("a.txt", b"one", expected_version=None)
        await workspace.write_file("a.txt", b"two", expected_version=v1)
        with pytest.raises(WorkspaceConflictError):
            await workspace.write_file("a.txt", b"three", expected_version=v1)

    async def test_update_of_missing_file_conflicts(self, workspace: S3Workspace) -> None:
        with pytest.raises(WorkspaceConflictError):
            await workspace.write_file("a.txt", b"x", expected_version="abc")

    async def test_internal_state_refused(self, workspace: S3Workspace) -> None:
        with pytest.raises(PermissionError):
            await workspace.write_file(".opendatasci/x", b"x", expected_version=None)


class TestGetVersion:
    async def test_file_version_matches_read(self, workspace: S3Workspace) -> None:
        await workspace.write_file("a.txt", b"x", expected_version=None)
        assert await workspace.get_version("a.txt") == (await workspace.read_file("a.txt")).version

    async def test_directory_version_tracks_contents(self, workspace: S3Workspace) -> None:
        v1 = await workspace.write_file("data/a.csv", b"1", expected_version=None)
        first = await workspace.get_version("data")
        assert await workspace.get_version("data/") == first
        await workspace.write_file("data/a.csv", b"2", expected_version=v1)
        assert await workspace.get_version("data") != first

    async def test_hidden_files_do_not_affect_directory_version(
        self, workspace: S3Workspace, client: Any
    ) -> None:
        await workspace.write_file("data/a.csv", b"1", expected_version=None)
        first = await workspace.get_version("data")
        _put(client, "t1/w1/data/.cache/x", b"junk")
        _put(client, "t1/w1/data/.hidden", b"junk")
        assert await workspace.get_version("data") == first

    async def test_whole_workspace(self, workspace: S3Workspace) -> None:
        await workspace.write_file("a.txt", b"x", expected_version=None)
        assert await workspace.get_version(".")

    async def test_prefix_is_not_a_partial_name_match(self, workspace: S3Workspace) -> None:
        await workspace.write_file("data2/a.csv", b"1", expected_version=None)
        with pytest.raises(FileNotFoundError):
            await workspace.get_version("data")

    async def test_missing_raises(self, workspace: S3Workspace) -> None:
        with pytest.raises(FileNotFoundError):
            await workspace.get_version("nothing")


async def test_concurrent_write_conflict_maps_to_conflict_error(
    workspace: S3Workspace, client: Any
) -> None:
    # moto never returns S3's 409 ConditionalRequestConflict; stub it instead.
    with Stubber(client) as stubber:
        stubber.add_client_error(
            "put_object", service_error_code="ConditionalRequestConflict", http_status_code=409
        )
        with pytest.raises(WorkspaceConflictError):
            await workspace.write_file("a.txt", b"x", expected_version=None)
