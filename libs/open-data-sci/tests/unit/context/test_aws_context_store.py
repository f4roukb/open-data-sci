"""Unit tests for DynamoDBContextStore, against moto's in-memory DynamoDB."""

import datetime
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import boto3
import pytest
from moto import mock_aws

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci.context import okf
from opendatasci.context.aws_context_store import DynamoDBContextStore, create_table
from opendatasci.workspace.desktop import DesktopWorkspace

_TABLE = "context"


@pytest.fixture
def client() -> Iterator[Any]:
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        create_table(client, _TABLE)
        yield client


@pytest.fixture
def workspace(tmp_path: Path) -> DesktopWorkspace:
    return DesktopWorkspace(tmp_path)


@pytest.fixture
def dataset(tmp_path: Path) -> str:
    p = tmp_path / "data" / "train.csv"
    p.parent.mkdir()
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    return "data/train.csv"


def _store(client: Any, workspace: DesktopWorkspace, tenant_id: str = "t1") -> DynamoDBContextStore:
    return DynamoDBContextStore(
        table_name=_TABLE, tenant_id=tenant_id, workspace=workspace, client=client
    )


@pytest.fixture
def store(client: Any, workspace: DesktopWorkspace) -> DynamoDBContextStore:
    return _store(client, workspace)


def _get(client: Any, pk: str, sk: str) -> str:
    return str(
        client.get_item(TableName=_TABLE, Key={"pk": {"S": pk}, "sk": {"S": sk}})["Item"][
            "document"
        ]["S"]
    )


def _put(client: Any, pk: str, sk: str, document: str) -> None:
    client.put_item(
        TableName=_TABLE, Item={"pk": {"S": pk}, "sk": {"S": sk}, "document": {"S": document}}
    )


# ---------------------------------------------------------------------------
# Dataset resolution
# ---------------------------------------------------------------------------


class TestResolution:
    async def test_get_profile_info_returns_relative_path_and_workspace_version(
        self, store: DynamoDBContextStore, workspace: DesktopWorkspace, dataset: str
    ) -> None:
        path, hash_hex, profile = await store.get_profile_info(f"./{dataset}")
        assert path == "data/train.csv"
        assert hash_hex == await workspace.get_version(dataset)
        assert profile is None

    async def test_missing_dataset_raises(self, store: DynamoDBContextStore) -> None:
        with pytest.raises(FileNotFoundError):
            await store.read_dataset_info("nope.csv")


# ---------------------------------------------------------------------------
# Notes and profiles as OKF documents
# ---------------------------------------------------------------------------


class TestDocuments:
    async def test_notes_item_holds_an_okf_document(
        self, store: DynamoDBContextStore, client: Any, dataset: str
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(dataset)
        ref = await store.update_dataset_info(dataset, "note")
        pk = f"t1#dataset#{hash_hex}"
        assert ref == f"dynamodb://{_TABLE}/{pk}/notes"
        meta, body = split_frontmatter(_get(client, pk, "notes"))
        assert meta["type"] == okf.NOTES_TYPE
        assert meta["title"] == "Notes on train.csv"
        assert meta["resource"] == "data/train.csv"
        assert meta["generated"]["by"].startswith("opendatasci/")
        datetime.datetime.fromisoformat(meta["generated"]["at"])
        assert meta[okf.CONTENT_HASH_KEY] == hash_hex
        assert body == "note\n"

    async def test_profile_item_holds_an_okf_document(
        self, store: DynamoDBContextStore, client: Any, dataset: str
    ) -> None:
        path, hash_hex, _ = await store.get_profile_info(dataset)
        await store.save_dataset_profile(path, hash_hex, "# Profile\n")
        meta, body = split_frontmatter(_get(client, f"t1#dataset#{hash_hex}", "profile"))
        assert meta["type"] == okf.PROFILE_TYPE
        assert meta["title"] == "Profile of train.csv"
        assert meta["resource"] == "data/train.csv"
        assert meta[okf.CONTENT_HASH_KEY] == hash_hex
        assert body == "# Profile\n"
        assert (await store.get_profile_info(dataset))[2] == "# Profile\n"

    async def test_read_without_notes(self, store: DynamoDBContextStore, dataset: str) -> None:
        info = await store.read_dataset_info(dataset)
        assert info == "# DATASET NOTES: train.csv\n\n_No notes recorded yet._\n"

    async def test_read_with_notes_only(self, store: DynamoDBContextStore, dataset: str) -> None:
        await store.update_dataset_info(dataset, "note")
        assert await store.read_dataset_info(dataset) == "# DATASET NOTES\n\nnote\n"

    async def test_read_with_profile_and_notes(
        self, store: DynamoDBContextStore, dataset: str
    ) -> None:
        path, hash_hex, _ = await store.get_profile_info(dataset)
        await store.save_dataset_profile(path, hash_hex, "# Profile\n")
        await store.update_dataset_info(dataset, "note")
        assert await store.read_dataset_info(dataset) == (
            "# DATASET PROFILING\n\n# Profile\n\n---\n\n# DATASET NOTES\n\nnote\n"
        )

    async def test_merge_appends_and_replace_overwrites(
        self, store: DynamoDBContextStore, dataset: str
    ) -> None:
        await store.update_dataset_info(dataset, "first")
        await store.update_dataset_info(dataset, "second", merge=True)
        assert await store.read_dataset_info(dataset) == "# DATASET NOTES\n\nfirst\n\nsecond\n"
        await store.update_dataset_info(dataset, "only", merge=False)
        assert await store.read_dataset_info(dataset) == "# DATASET NOTES\n\nonly\n"

    async def test_update_keeps_fields_people_added(
        self, store: DynamoDBContextStore, client: Any, dataset: str
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(dataset)
        await store.update_dataset_info(dataset, "first")
        pk = f"t1#dataset#{hash_hex}"
        meta, body = split_frontmatter(_get(client, pk, "notes"))
        meta["tags"] = ["sales"]
        _put(client, pk, "notes", join_frontmatter(meta, body))

        await store.update_dataset_info(dataset, "second")
        assert split_frontmatter(_get(client, pk, "notes"))[0]["tags"] == ["sales"]

    async def test_read_reports_status_notices(
        self, store: DynamoDBContextStore, client: Any, dataset: str
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(dataset)
        await store.update_dataset_info(dataset, "note")
        pk = f"t1#dataset#{hash_hex}"
        meta, body = split_frontmatter(_get(client, pk, "notes"))
        meta["stale_after"] = "2000-01-01T00:00:00Z"
        _put(client, pk, "notes", join_frontmatter(meta, body))
        info = await store.read_dataset_info(dataset)
        assert info.startswith("# DATASET NOTES\n\n> **Status:** stale since 2000-01-01")

    async def test_tenants_do_not_share_dataset_knowledge(
        self, client: Any, workspace: DesktopWorkspace, dataset: str
    ) -> None:
        a, b = _store(client, workspace, "a"), _store(client, workspace, "b")
        path, hash_hex, _ = await a.get_profile_info(dataset)
        await a.update_dataset_info(dataset, "secret")
        await a.save_dataset_profile(path, hash_hex, "# Profile\n")
        assert "secret" not in await b.read_dataset_info(dataset)
        assert (await b.get_profile_info(dataset))[2] is None


# ---------------------------------------------------------------------------
# Plans
# ---------------------------------------------------------------------------


class TestPlans:
    async def test_no_plan_initially(self, store: DynamoDBContextStore) -> None:
        assert await store.get_current_plan("s1") is None

    async def test_save_plan_keeps_only_the_newest(
        self, store: DynamoDBContextStore, client: Any
    ) -> None:
        await store.save_plan("s1", "v1")
        await store.save_plan("s1", "v2")
        plan = await store.get_current_plan("s1")
        assert plan is not None
        assert plan.content == "v2"
        datetime.datetime.fromisoformat(plan.metadata["created_at"])
        assert len(client.scan(TableName=_TABLE)["Items"]) == 1

    async def test_clear_plans(self, store: DynamoDBContextStore) -> None:
        await store.save_plan("s1", "v1")
        await store.save_plan("s2", "other")
        await store.clear_plans("s1")
        assert await store.get_current_plan("s1") is None
        assert await store.get_current_plan("s2") is not None

    async def test_session_id_is_not_a_prefix_match(self, store: DynamoDBContextStore) -> None:
        await store.save_plan("s10", "x")
        assert await store.get_current_plan("s1") is None

    async def test_tenants_do_not_share_plans(
        self, client: Any, workspace: DesktopWorkspace
    ) -> None:
        await _store(client, workspace, "a").save_plan("s1", "secret")
        assert await _store(client, workspace, "b").get_current_plan("s1") is None


async def test_session_yields_the_store(store: DynamoDBContextStore) -> None:
    async with store.session() as s:
        assert s is store
