"""Unit tests for opendatasci.context.desktop."""

import datetime
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci._utils.hash_utils import hash_path
from opendatasci.context import okf
from opendatasci.context.desktop import _KNOWLEDGE_DIR, DesktopContextStore
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    p = tmp_path / "workspace"
    p.mkdir()
    return p


@pytest.fixture
def ctx(workspace: Path) -> DesktopContextStore:
    return DesktopContextStore(workspace)


def _stored(store: DesktopContextStore, kind: str, hash_hex: str) -> str | None:
    """The body of the dataset's stored *kind* ("notes" or "profile") concept, if any."""
    path = store.root / _KNOWLEDGE_DIR / "datasets" / hash_hex / f"{kind}.md"
    return split_frontmatter(path.read_text(encoding="utf-8"))[1] if path.exists() else None


def _write_dataset(workspace: Path, name: str = "data.csv", content: str = "a,b\n1,2\n") -> Path:
    """Write a dummy dataset file and return its absolute path."""
    p = workspace / name
    p.write_text(content, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# root property
# ---------------------------------------------------------------------------


class TestRoot:
    def test_root_is_opendatasci_directory_under_workspace(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        assert ctx.root == workspace / OPENDATASCI_DIRNAME

    async def test_root_is_created_on_session_entry(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        assert not (workspace / OPENDATASCI_DIRNAME).exists()
        async with ctx.session():
            assert (workspace / OPENDATASCI_DIRNAME).exists()

    async def test_root_is_a_directory_after_session_entry(self, ctx: DesktopContextStore) -> None:
        async with ctx.session():
            assert ctx.root.is_dir()

    def test_root_is_idempotent(self, ctx: DesktopContextStore) -> None:
        r1 = ctx.root
        r2 = ctx.root
        assert r1 == r2

    async def test_root_creation_is_idempotent(self, ctx: DesktopContextStore) -> None:
        async with ctx.session():
            pass
        async with ctx.session():  # second entry must not raise
            pass


# ---------------------------------------------------------------------------
# Storage layout
# ---------------------------------------------------------------------------


class TestStorageLayout:
    def test_knowledge_root_under_opendatasci(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        assert ctx._knowledge_root == workspace / OPENDATASCI_DIRNAME / _KNOWLEDGE_DIR


# ---------------------------------------------------------------------------
# read_dataset_info
# ---------------------------------------------------------------------------


class TestReadDatasetInfo:
    async def test_raises_for_missing_dataset(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            await ctx.read_dataset_info(str(workspace / "nonexistent.csv"))

    async def test_returns_string(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        result = await ctx.read_dataset_info(str(p))
        assert isinstance(result, str)

    async def test_default_content_contains_dataset_name(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace, "report.csv")
        result = await ctx.read_dataset_info(str(p))
        assert "report.csv" in result

    async def test_default_content_contains_placeholder(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        result = await ctx.read_dataset_info(str(p))
        assert "No notes recorded yet" in result

    async def test_default_content_has_notes_header(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        result = await ctx.read_dataset_info(str(p))
        assert "# DATASET NOTES" in result

    async def test_existing_notes_are_returned(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "# My Notes", merge=False)
        result = await ctx.read_dataset_info(str(p))
        assert "# My Notes" in result

    async def test_profile_section_prepended_when_present(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        hash_hex = await hash_path(p)
        await ctx.update_dataset_info(str(p), "notes text", merge=False)
        await ctx.save_dataset_profile(str(p), hash_hex, "profile content")
        result = await ctx.read_dataset_info(str(p))
        assert result.index("# DATASET PROFILING") < result.index("# DATASET NOTES")
        assert "profile content" in result
        assert "notes text" in result

    async def test_profiling_header_present_when_profile_exists(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        hash_hex = await hash_path(p)
        await ctx.update_dataset_info(str(p), "notes", merge=False)
        await ctx.save_dataset_profile(str(p), hash_hex, "profile")
        result = await ctx.read_dataset_info(str(p))
        assert "# DATASET PROFILING" in result

    async def test_separator_present_when_profile_exists(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        hash_hex = await hash_path(p)
        await ctx.update_dataset_info(str(p), "notes", merge=False)
        await ctx.save_dataset_profile(str(p), hash_hex, "profile")
        result = await ctx.read_dataset_info(str(p))
        assert "---" in result

    async def test_no_profiling_header_when_profile_absent(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "notes", merge=False)
        result = await ctx.read_dataset_info(str(p))
        assert "# DATASET PROFILING" not in result
        assert "---" not in result

    async def test_no_file_written_to_disk(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        await ctx.read_dataset_info(str(p))
        assert not (workspace / "context").exists()

    async def test_accepts_relative_dataset_path(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        _write_dataset(workspace, "rel.csv")
        result = await ctx.read_dataset_info("rel.csv")
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# update_dataset_info
# ---------------------------------------------------------------------------


class TestUpdateDatasetInfo:
    async def test_raises_for_missing_dataset(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            await ctx.update_dataset_info(str(workspace / "ghost.csv"), "text")

    async def test_returns_string_path(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        result = await ctx.update_dataset_info(str(p), "some notes")
        assert isinstance(result, str)

    async def test_returned_path_is_inside_knowledge_dir(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        result = await ctx.update_dataset_info(str(p), "some notes")
        assert Path(result).is_relative_to(ctx._knowledge_root)

    async def test_notes_are_persisted(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "my note")
        result = await ctx.read_dataset_info(str(p))
        assert "my note" in result

    async def test_merge_true_appends_to_existing(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "first entry", merge=False)
        await ctx.update_dataset_info(str(p), "second entry", merge=True)
        result = await ctx.read_dataset_info(str(p))
        assert "first entry" in result
        assert "second entry" in result

    async def test_merge_false_replaces_content(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "first", merge=True)
        await ctx.update_dataset_info(str(p), "replacement", merge=False)
        result = await ctx.read_dataset_info(str(p))
        assert "replacement" in result
        assert "first" not in result

    async def test_merge_with_no_existing_uses_only_update(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "fresh note", merge=True)
        result = await ctx.read_dataset_info(str(p))
        assert "fresh note" in result

    async def test_update_is_stripped_before_saving(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "  padded  ", merge=False)
        notes = _stored(ctx, "notes", await hash_path(p))
        assert notes == "padded\n"

    async def test_saves_with_correct_hash(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "note")
        hash_hex = await hash_path(p)
        assert _stored(ctx, "notes", hash_hex) is not None

    async def test_does_not_write_profile(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "note")
        _, _, profile = await ctx.get_profile_info(str(p))
        assert profile is None

    async def test_no_mirror_file_written(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        await ctx.update_dataset_info(str(p), "note")
        assert not (workspace / "context").exists()


# ---------------------------------------------------------------------------
# get_profile_info
# ---------------------------------------------------------------------------


class TestGetProfileInfo:
    async def test_raises_for_missing_dataset(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            await ctx.get_profile_info(str(workspace / "nope.csv"))

    async def test_returns_three_tuple(self, ctx: DesktopContextStore, workspace: Path) -> None:
        p = _write_dataset(workspace)
        result = await ctx.get_profile_info(str(p))
        assert len(result) == 3

    async def test_first_element_is_resolved_path(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        resolved, _, _ = await ctx.get_profile_info(str(p))
        assert Path(resolved) == p.resolve()

    async def test_second_element_is_string_hash(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        _, hash_hex, _ = await ctx.get_profile_info(str(p))
        assert isinstance(hash_hex, str)
        assert len(hash_hex) > 0

    async def test_third_element_is_none_when_no_profile(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        _, _, existing = await ctx.get_profile_info(str(p))
        assert existing is None

    async def test_third_element_returns_existing_profile(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        hash_hex = await hash_path(p)
        await ctx.save_dataset_profile(str(p), hash_hex, "# Cached")
        _, _, existing = await ctx.get_profile_info(str(p))
        assert existing == "# Cached"

    async def test_same_file_produces_same_hash(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p = _write_dataset(workspace)
        _, hash1, _ = await ctx.get_profile_info(str(p))
        _, hash2, _ = await ctx.get_profile_info(str(p))
        assert hash1 == hash2

    async def test_different_files_produce_different_hashes(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        p1 = _write_dataset(workspace, "a.csv", "1,2\n")
        p2 = _write_dataset(workspace, "b.csv", "3,4\n")
        _, h1, _ = await ctx.get_profile_info(str(p1))
        _, h2, _ = await ctx.get_profile_info(str(p2))
        assert h1 != h2


# ---------------------------------------------------------------------------
# save_dataset_profile
# ---------------------------------------------------------------------------


class TestSaveDatasetProfile:
    async def test_profile_is_retrievable_after_save(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        await ctx.save_dataset_profile(str(workspace / "data.csv"), "abc", "content")
        assert _stored(ctx, "profile", "abc") == "content"

    async def test_save_profile_persists_to_disk(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        await ctx.save_dataset_profile(str(workspace / "data.csv"), "myhash", "# Card")
        expected = workspace / OPENDATASCI_DIRNAME / _KNOWLEDGE_DIR / "datasets" / "myhash"
        assert (expected / "profile.md").read_text(encoding="utf-8").endswith("---\n# Card")

    async def test_overwrites_existing_profile(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        await ctx.save_dataset_profile(str(workspace / "data.csv"), "h", "v1")
        await ctx.save_dataset_profile(str(workspace / "data.csv"), "h", "v2")
        assert _stored(ctx, "profile", "h") == "v2"

    async def test_different_hashes_stored_independently(
        self, ctx: DesktopContextStore, workspace: Path
    ) -> None:
        await ctx.save_dataset_profile(str(workspace / "a.csv"), "h1", "first")
        await ctx.save_dataset_profile(str(workspace / "b.csv"), "h2", "second")
        assert _stored(ctx, "profile", "h1") == "first"
        assert _stored(ctx, "profile", "h2") == "second"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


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
        assert _stored(store, "notes", hash_hex) == "note\n"
        assert _stored(store, "profile", hash_hex) == "profile"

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
        self, store: DesktopContextStore, workspace: Path
    ) -> None:
        await store.save_plan("s1", "plan")
        assert store._plans_root == workspace / OPENDATASCI_DIRNAME / "plans"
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
