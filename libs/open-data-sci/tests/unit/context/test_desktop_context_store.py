"""Unit tests for DesktopContextStore — file-based storage internals."""

import datetime
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci.context import okf
from opendatasci.context.desktop import _KNOWLEDGE_DIR, DesktopContextStore
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def store(workspace: Path) -> DesktopContextStore:
    return DesktopContextStore(workspace)


@pytest.fixture
def dataset(workspace: Path) -> Path:
    p = workspace / "data" / "train.csv"
    p.parent.mkdir()
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    return p


def _meta(path: Path) -> dict:
    return split_frontmatter(path.read_text(encoding="utf-8"))[0]


def _knowledge(workspace: Path) -> Path:
    return workspace / OPENDATASCI_DIRNAME / _KNOWLEDGE_DIR


# ---------------------------------------------------------------------------
# OKF bundle layout
# ---------------------------------------------------------------------------


class TestOkfLayout:
    async def test_notes_and_profile_live_in_a_folder_per_content_hash(
        self, store: DesktopContextStore, dataset: Path, workspace: Path
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(str(dataset))
        notes_path = await store.update_dataset_info(str(dataset), "note")
        await store.save_dataset_profile(str(dataset), hash_hex, "# Profile\n")
        folder = _knowledge(workspace) / "datasets" / hash_hex
        assert Path(notes_path) == folder / "notes.md"
        assert (folder / "profile.md").exists()

    async def test_notes_frontmatter(
        self, store: DesktopContextStore, dataset: Path, workspace: Path
    ) -> None:
        notes_path = Path(await store.update_dataset_info(str(dataset), "note"))
        meta, body = split_frontmatter(notes_path.read_text(encoding="utf-8"))
        assert meta["type"] == okf.NOTES_TYPE
        assert meta["title"] == "Notes on train.csv"
        assert meta["resource"] == "data/train.csv"
        assert meta["generated"]["by"].startswith("opendatasci/")
        datetime.datetime.fromisoformat(meta["generated"]["at"])
        assert meta[okf.CONTENT_HASH_KEY] == notes_path.parent.name
        assert body == "note\n"

    async def test_profile_frontmatter(
        self, store: DesktopContextStore, dataset: Path, workspace: Path
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(str(dataset))
        await store.save_dataset_profile(str(dataset), hash_hex, "# Profile\n")
        path = _knowledge(workspace) / "datasets" / hash_hex / "profile.md"
        meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
        assert meta["type"] == okf.PROFILE_TYPE
        assert meta["title"] == "Profile of train.csv"
        assert meta["resource"] == "data/train.csv"
        assert meta[okf.CONTENT_HASH_KEY] == hash_hex
        assert body == "# Profile\n"

    async def test_dataset_outside_the_workspace_keeps_its_absolute_path(
        self, tmp_path: Path
    ) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        outside = tmp_path / "elsewhere.csv"
        outside.write_text("x\n1\n", encoding="utf-8")
        notes_path = await DesktopContextStore(workspace).update_dataset_info(str(outside), "n")
        assert _meta(Path(notes_path))["resource"] == str(outside.resolve())

    async def test_profile_and_notes_are_stored_independently(
        self, store: DesktopContextStore, dataset: Path
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(str(dataset))
        await store.update_dataset_info(str(dataset), "note")
        await store.save_dataset_profile(str(dataset), hash_hex, "profile")
        assert store._load_notes(hash_hex) == "note\n"
        assert store._load_profile(hash_hex) == "profile"

    async def test_bodies_are_returned_without_frontmatter(
        self, store: DesktopContextStore, dataset: Path
    ) -> None:
        await store.update_dataset_info(str(dataset), "note")
        info = await store.read_dataset_info(str(dataset))
        assert "x-opendatasci" not in info
        assert "generated:" not in info


# ---------------------------------------------------------------------------
# Notes kept by people
# ---------------------------------------------------------------------------


class TestEditedByPeople:
    async def test_update_keeps_fields_people_added(
        self, store: DesktopContextStore, dataset: Path
    ) -> None:
        notes_path = Path(await store.update_dataset_info(str(dataset), "first"))
        meta, body = split_frontmatter(notes_path.read_text(encoding="utf-8"))
        meta["tags"] = ["sales"]
        meta["verified"] = [{"by": "human:ana", "at": "2020-01-01T00:00:00+00:00"}]
        notes_path.write_text(join_frontmatter(meta, body), encoding="utf-8")

        await store.update_dataset_info(str(dataset), "second", merge=True)

        updated = _meta(notes_path)
        assert updated["tags"] == ["sales"]
        assert updated["verified"] == meta["verified"]
        assert updated["generated"]["at"] >= meta["generated"]["at"]

    async def test_notes_file_without_frontmatter_is_read_whole(
        self, store: DesktopContextStore, dataset: Path
    ) -> None:
        notes_path = Path(await store.update_dataset_info(str(dataset), "x"))
        notes_path.write_text("Hand-written notes\n", encoding="utf-8")
        assert "Hand-written notes" in await store.read_dataset_info(str(dataset))

    async def test_notes_without_frontmatter_gain_one_on_update(
        self, store: DesktopContextStore, dataset: Path
    ) -> None:
        notes_path = Path(await store.update_dataset_info(str(dataset), "x"))
        notes_path.write_text("Moved notes\n", encoding="utf-8")
        await store.update_dataset_info(str(dataset), "new", merge=True)
        meta, body = split_frontmatter(notes_path.read_text(encoding="utf-8"))
        assert meta["type"] == okf.NOTES_TYPE
        assert body == "Moved notes\n\nnew\n"

    async def test_read_reports_stale_notes(
        self, store: DesktopContextStore, dataset: Path
    ) -> None:
        notes_path = Path(await store.update_dataset_info(str(dataset), "note"))
        meta, body = split_frontmatter(notes_path.read_text(encoding="utf-8"))
        meta["stale_after"] = "2000-01-01T00:00:00Z"
        notes_path.write_text(join_frontmatter(meta, body), encoding="utf-8")
        assert "stale since 2000-01-01" in await store.read_dataset_info(str(dataset))

    async def test_read_reports_a_current_human_review(
        self, store: DesktopContextStore, dataset: Path
    ) -> None:
        notes_path = Path(await store.update_dataset_info(str(dataset), "note"))
        meta, body = split_frontmatter(notes_path.read_text(encoding="utf-8"))
        meta["verified"] = [{"by": "human:ana", "at": "2999-01-01T00:00:00Z"}]
        notes_path.write_text(join_frontmatter(meta, body), encoding="utf-8")
        assert "human-reviewed by human:ana" in await store.read_dataset_info(str(dataset))

    async def test_read_reports_a_deprecated_profile(
        self, store: DesktopContextStore, dataset: Path, workspace: Path
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(str(dataset))
        await store.save_dataset_profile(str(dataset), hash_hex, "# Profile\n")
        path = _knowledge(workspace) / "datasets" / hash_hex / "profile.md"
        meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
        meta["status"] = "deprecated"
        path.write_text(join_frontmatter(meta, body), encoding="utf-8")
        info = await store.read_dataset_info(str(dataset))
        assert info.index("deprecated") < info.index("# DATASET NOTES")


# ---------------------------------------------------------------------------
# Bundle index
# ---------------------------------------------------------------------------


class TestIndex:
    def test_no_index_before_anything_is_stored(
        self, store: DesktopContextStore, workspace: Path
    ) -> None:
        assert not (_knowledge(workspace) / "index.md").exists()

    async def test_index_lists_stored_concepts(
        self, store: DesktopContextStore, dataset: Path, workspace: Path
    ) -> None:
        _, hash_hex, _ = await store.get_profile_info(str(dataset))
        await store.update_dataset_info(str(dataset), "note")
        await store.save_dataset_profile(str(dataset), hash_hex, "# Profile\n")

        meta, body = split_frontmatter(
            (_knowledge(workspace) / "index.md").read_text(encoding="utf-8")
        )
        assert meta["okf_version"] == okf.OKF_VERSION
        assert f"[Notes on train.csv](datasets/{hash_hex}/notes.md)" in body
        assert f"[Profile of train.csv](datasets/{hash_hex}/profile.md)" in body

    async def test_index_skips_markdown_without_a_type(
        self, store: DesktopContextStore, dataset: Path, workspace: Path
    ) -> None:
        stray = _knowledge(workspace) / "README.md"
        stray.parent.mkdir(parents=True)
        stray.write_text("# Read me\n", encoding="utf-8")
        await store.update_dataset_info(str(dataset), "note")
        body = split_frontmatter((_knowledge(workspace) / "index.md").read_text())[1]
        assert "README" not in body


# ---------------------------------------------------------------------------
# DesktopContextStore — plan storage
# ---------------------------------------------------------------------------


class TestDesktopContextStorePlans:
    async def test_initial_get_current_plan_is_none(self, store: DesktopContextStore) -> None:
        assert await store.get_current_plan("abc123") is None

    async def test_save_plan_then_get_current_plan_returns_it(
        self, store: DesktopContextStore
    ) -> None:
        await store.save_plan("abc123", "my plan")
        plan = await store.get_current_plan("abc123")
        assert plan is not None
        assert plan.content == "my plan"

    async def test_save_plan_overwrites_previous(self, store: DesktopContextStore) -> None:
        await store.save_plan("abc123", "plan v1")
        await store.save_plan("abc123", "plan v2")
        plan = await store.get_current_plan("abc123")
        assert plan is not None
        assert plan.content == "plan v2"

    async def test_save_plan_stamps_created_at_metadata(self, store: DesktopContextStore) -> None:
        await store.save_plan("abc123", "x")
        plan = await store.get_current_plan("abc123")
        assert plan is not None
        assert "created_at" in plan.metadata

    def test_prune_no_op_when_plans_dir_missing(self, store: DesktopContextStore) -> None:
        store.prune()  # Must not raise

    async def test_plans_live_under_opendatasci_dir(
        self, store: DesktopContextStore, tmp_path: Path
    ) -> None:
        await store.save_plan("s1", "plan")
        assert store._plans_root == tmp_path / OPENDATASCI_DIRNAME / "plans"
        assert store._plans_root.exists()

    async def test_save_plan_writes_json_file(self, store: DesktopContextStore) -> None:
        await store.save_plan("testsid", "my plan content")
        files = list(store._plans_root.glob("*.json"))
        assert len(files) == 1
        data = json.loads(files[0].read_text(encoding="utf-8"))
        assert data["content"] == "my plan content"

    async def test_save_plan_creates_directory(self, store: DesktopContextStore) -> None:
        await store.save_plan("s1", "plan")
        assert store._plans_root.exists()

    async def test_filename_starts_with_session_id(self, store: DesktopContextStore) -> None:
        await store.save_plan("myid1234", "x")
        files = list(store._plans_root.glob("*.json"))
        assert files[0].name.startswith("myid1234_")

    def test_prune_keeps_only_latest_per_session(self, store: DesktopContextStore) -> None:
        plans = store._plans_root
        plans.mkdir(parents=True)
        (plans / "sess01_20240101T000000Z.json").write_text(
            json.dumps({"content": "plan v1", "metadata": {}})
        )
        (plans / "sess01_20240101T000001Z.json").write_text(
            json.dumps({"content": "plan v2", "metadata": {}})
        )
        store.prune()
        files = list(plans.glob("sess01_*.json"))
        assert len(files) == 1
        assert json.loads(files[0].read_text(encoding="utf-8"))["content"] == "plan v2"

    async def test_prune_preserves_other_sessions(self, store: DesktopContextStore) -> None:
        plans = store._plans_root
        plans.mkdir(parents=True)
        (plans / "other123_20240101T000000Z.json").write_text(
            json.dumps({"content": "other session plan", "metadata": {}})
        )
        await store.save_plan("sess01", "plan v1")
        assert (plans / "other123_20240101T000000Z.json").exists()

    def test_explicit_prune_removes_stale_files(self, store: DesktopContextStore) -> None:
        plans = store._plans_root
        plans.mkdir(parents=True)
        (plans / "sess01_20240101T000000Z.json").write_text(
            json.dumps({"content": "old", "metadata": {}})
        )
        (plans / "sess01_20240101T000001Z.json").write_text(
            json.dumps({"content": "new", "metadata": {}})
        )
        store.prune()
        files = list(plans.glob("sess01_*.json"))
        assert len(files) == 1
        assert json.loads(files[0].read_text())["content"] == "new"

    async def test_get_current_plan_reads_from_disk_not_memory(self, tmp_path: Path) -> None:
        writer = DesktopContextStore(tmp_path)
        await writer.save_plan("s1", "persisted plan")

        fresh_store = DesktopContextStore(tmp_path)
        plan = await fresh_store.get_current_plan("s1")
        assert plan is not None
        assert plan.content == "persisted plan"

    async def test_get_current_plan_loads_from_disk_after_restart(self, tmp_path: Path) -> None:
        store = DesktopContextStore(tmp_path)
        await store.save_plan("s1", "persisted plan")

        fresh_store = DesktopContextStore(tmp_path)
        plan = await fresh_store.get_current_plan("s1")
        assert plan is not None
        assert plan.content == "persisted plan"

    async def test_get_current_plan_returns_latest_of_multiple_disk_files(
        self, store: DesktopContextStore
    ) -> None:
        plans = store._plans_root
        plans.mkdir(parents=True)
        (plans / "s1_20240101T000000Z.json").write_text(
            json.dumps({"content": "old plan", "metadata": {}})
        )
        (plans / "s1_20240101T000001Z.json").write_text(
            json.dumps({"content": "new plan", "metadata": {}})
        )

        plan = await store.get_current_plan("s1")
        assert plan is not None
        assert plan.content == "new plan"

    async def test_get_current_plan_ignores_other_session_files(
        self, store: DesktopContextStore
    ) -> None:
        plans = store._plans_root
        plans.mkdir(parents=True)
        (plans / "othersid_20240101T000000Z.json").write_text(
            json.dumps({"content": "other session plan", "metadata": {}})
        )

        assert await store.get_current_plan("mysessid") is None

    async def test_get_current_plan_does_not_match_session_id_prefix(
        self, store: DesktopContextStore
    ) -> None:
        plans = store._plans_root
        plans.mkdir(parents=True)
        (plans / "s10_20240101T000000Z.json").write_text(
            json.dumps({"content": "s10 plan", "metadata": {}})
        )

        assert await store.get_current_plan("s1") is None

    async def test_get_current_plan_returns_none_when_dir_missing(
        self, store: DesktopContextStore
    ) -> None:
        assert await store.get_current_plan("s1") is None

    async def test_get_current_plan_returns_none_on_read_error(
        self, store: DesktopContextStore
    ) -> None:
        await store.save_plan("s1", "cached plan")

        with patch("pathlib.Path.read_text", side_effect=OSError("disk error")):
            result = await store.get_current_plan("s1")

        # No in-memory fallback — get_current_plan always resolves fresh from disk.
        assert result is None

    async def test_clear_plans_removes_all_session_plans(self, store: DesktopContextStore) -> None:
        plans = store._plans_root
        plans.mkdir(parents=True)
        (plans / "s1_20240101T000000Z.json").write_text(
            json.dumps({"content": "old", "metadata": {}})
        )
        (plans / "s1_20240101T000001Z.json").write_text(
            json.dumps({"content": "new", "metadata": {}})
        )
        await store.clear_plans("s1")
        assert await store.get_current_plan("s1") is None
        assert list(plans.glob("s1_*.json")) == []

    async def test_clear_plans_preserves_other_sessions(self, store: DesktopContextStore) -> None:
        await store.save_plan("s1", "mine")
        await store.save_plan("other", "theirs")
        await store.clear_plans("s1")
        assert await store.get_current_plan("s1") is None
        other = await store.get_current_plan("other")
        assert other is not None
        assert other.content == "theirs"

    async def test_clear_plans_no_op_when_dir_missing(self, store: DesktopContextStore) -> None:
        await store.clear_plans("s1")  # Must not raise
