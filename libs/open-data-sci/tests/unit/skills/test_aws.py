"""Unit tests for opendatasci.skills.aws (S3SkillStore, against moto)."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import boto3
import pytest
from moto import mock_aws

from opendatasci.configs import OpenDataSciMode
from opendatasci.skills import Skill, SkillFile
from opendatasci.skills.aws import S3SkillStore
from opendatasci.skills.desktop import DesktopSkillStore

_BUCKET = "test-bucket"


@pytest.fixture
def client() -> Iterator[Any]:
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=_BUCKET)
        yield s3


@pytest.fixture
def store(client: Any) -> S3SkillStore:
    return S3SkillStore(bucket=_BUCKET, tenant_id="t1", client=client)


def _put(client: Any, key: str, body: str | bytes) -> None:
    client.put_object(Bucket=_BUCKET, Key=key, Body=body)


def _skill_md(description: str, body: str = "Body.") -> str:
    return f"---\nname: ignored\ndescription: {description}\n---\n{body}"


class TestSkills:
    async def test_a_skill_that_cannot_be_read_leaves_the_others(
        self, store: S3SkillStore, client: Any
    ) -> None:
        _put(client, "t1/skills/good/SKILL.md", _skill_md("Good."))
        _put(client, "t1/skills/bad/SKILL.md", b"\xff\xfe")
        assert list(await store.list_skills()) == ["good"]
        assert await store.load("bad") is None

    async def test_load_parses_frontmatter_and_uses_folder_name(
        self, store: S3SkillStore, client: Any
    ) -> None:
        _put(client, "t1/skills/eda/SKILL.md", _skill_md("Explore data.", "Do EDA."))
        assert await store.load("eda") == Skill(
            name="eda", description="Explore data.", content="Do EDA."
        )

    async def test_skill_md_without_frontmatter(self, store: S3SkillStore, client: Any) -> None:
        _put(client, "t1/skills/plain/SKILL.md", "Just text.")
        assert await store.load("plain") == Skill(
            name="plain", description="", content="Just text."
        )

    async def test_list_skills_ignores_folders_without_skill_md(
        self, store: S3SkillStore, client: Any
    ) -> None:
        _put(client, "t1/skills/a/SKILL.md", _skill_md("A"))
        _put(client, "t1/skills/a/references/SKILL.md", _skill_md("nested"))
        _put(client, "t1/skills/b/notes.md", "no skill here")
        assert set(await store.list_skills()) == {"a"}

    async def test_custom_prefix(self, client: Any) -> None:
        _put(client, "t1/custom/x/SKILL.md", _skill_md("X"))
        store = S3SkillStore(bucket=_BUCKET, tenant_id="t1", prefix="custom/", client=client)
        assert set(await store.list_skills()) == {"x"}

    async def test_other_tenant_is_invisible(self, store: S3SkillStore, client: Any) -> None:
        _put(client, "t2/skills/secret/SKILL.md", _skill_md("S"))
        assert await store.load("secret") is None
        assert await store.list_skills() == {}

    async def test_missing_skill(self, store: S3SkillStore) -> None:
        assert await store.load("missing") is None


class TestFallback:
    @pytest.fixture
    def fallback(self, tmp_path: Path) -> DesktopSkillStore:
        for name in ("shared", "fallback-only"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "SKILL.md").write_text(_skill_md(f"fallback {name}"))
            (tmp_path / name / "ref.md").write_text(f"fallback ref {name}")
        return DesktopSkillStore([tmp_path])

    @pytest.fixture
    def store(self, client: Any, fallback: DesktopSkillStore) -> S3SkillStore:
        _put(client, "t1/skills/shared/SKILL.md", _skill_md("s3 shared"))
        return S3SkillStore(bucket=_BUCKET, tenant_id="t1", client=client, fallback=fallback)

    async def test_s3_wins_on_clash(self, store: S3SkillStore) -> None:
        skills = await store.list_skills()
        assert set(skills) == {"shared", "fallback-only"}
        assert skills["shared"].description == "s3 shared"
        assert (await store.load("shared")) == skills["shared"]

    async def test_missing_from_s3_falls_back(self, store: S3SkillStore) -> None:
        skill = await store.load("fallback-only")
        assert skill is not None and skill.description == "fallback fallback-only"
        file = await store.load_file("fallback-only", "ref.md")
        assert file is not None and file.content == "fallback ref fallback-only"

    async def test_load_file_does_not_fall_back_for_s3_skill(self, store: S3SkillStore) -> None:
        assert await store.load_file("shared", "ref.md") is None


class TestLoadFile:
    @pytest.fixture(autouse=True)
    def _skill(self, client: Any) -> None:
        _put(client, "t1/skills/eda/SKILL.md", _skill_md("E"))
        _put(client, "t1/skills/eda/references/guide.md", "Guide.")
        _put(client, "t1/skills/eda/assets/blob.bin", b"\xff\xfe\x00")
        _put(client, "t1/skills/other/SKILL.md", _skill_md("O"))

    async def test_reads_bundled_file(self, store: S3SkillStore) -> None:
        assert await store.load_file("eda", "references/guide.md") == SkillFile(
            skill="eda", path="references/guide.md", content="Guide."
        )

    async def test_missing_file(self, store: S3SkillStore) -> None:
        assert await store.load_file("eda", "nope.md") is None

    async def test_missing_skill(self, store: S3SkillStore) -> None:
        assert await store.load_file("nope", "SKILL.md") is None

    async def test_non_utf8_file(self, store: S3SkillStore) -> None:
        assert await store.load_file("eda", "assets/blob.bin") is None

    @pytest.mark.parametrize("path", ["../other/SKILL.md", "/t1/skills/other/SKILL.md", ".."])
    async def test_escaping_path_refused(self, store: S3SkillStore, path: str) -> None:
        assert await store.load_file("eda", path) is None

    @pytest.mark.parametrize("skill", ["..", "eda/..", "."])
    async def test_escaping_skill_name_refused(self, store: S3SkillStore, skill: str) -> None:
        assert await store.load(skill) is None
        assert await store.load_file(skill, "other/SKILL.md") is None


class TestModes:
    async def test_hides_skills_of_other_modes_including_the_fallbacks(
        self, client: Any, tmp_path: Path
    ) -> None:
        desktop_only = "---\nmetadata:\n  app-modes: desktop\n---\nBody."
        _put(client, "t1/skills/s3-desktop/SKILL.md", desktop_only)
        _put(client, "t1/skills/s3-everywhere/SKILL.md", _skill_md("E"))
        (tmp_path / "fallback-desktop").mkdir()
        (tmp_path / "fallback-desktop" / "SKILL.md").write_text(desktop_only)
        store = S3SkillStore(
            bucket=_BUCKET,
            tenant_id="t1",
            client=client,
            fallback=DesktopSkillStore([tmp_path]),
            mode=OpenDataSciMode.CLOUD,
        )
        assert set(await store.list_skills()) == {"s3-everywhere"}
        assert await store.load("s3-desktop") is None
        assert await store.load("fallback-desktop") is None
