"""Unit tests for opendatasci.skills.base (Skill, SkillFile, BaseSkillStore)."""

import pytest

from opendatasci.configs import OpenDataSciMode
from opendatasci.skills import BaseSkillStore, Skill, SkillFile

_DESKTOP_ONLY = Skill.parse("d", "---\nmetadata:\n  opendatasci-modes: desktop\n---\nBody.")


class _DictSkillStore(BaseSkillStore):
    def __init__(self, *skills: Skill, mode: OpenDataSciMode | None = None) -> None:
        super().__init__(mode)
        self._skills = {s.name: s for s in skills}

    async def _list_skills(self) -> dict[str, Skill]:
        return dict(self._skills)

    async def _load(self, name: str) -> Skill | None:
        return self._skills.get(name)

    async def _load_file(self, skill: str, path: str) -> SkillFile | None:
        return SkillFile(skill=skill, path=path, content="x")


class TestParse:
    def test_reads_description_and_body(self) -> None:
        skill = Skill.parse("s", "---\nname: s\ndescription: d\n---\nBody.")
        assert (skill.name, skill.description, skill.content.strip()) == ("s", "d", "Body.")

    def test_missing_description_defaults_to_empty(self) -> None:
        assert Skill.parse("s", "Body.").description == ""


class TestModes:
    """``metadata.opendatasci-modes`` restricts a skill to some modes; by default it has every mode."""

    def test_every_mode_by_default(self) -> None:
        skill = Skill.parse("s", "---\ndescription: d\n---\nBody.")
        assert skill.modes == frozenset()
        assert all(skill.available_in(mode) for mode in OpenDataSciMode)

    def test_restricted_to_the_listed_modes(self) -> None:
        assert _DESKTOP_ONLY.modes == frozenset({OpenDataSciMode.DESKTOP})
        assert _DESKTOP_ONLY.available_in(OpenDataSciMode.DESKTOP)
        assert not _DESKTOP_ONLY.available_in(OpenDataSciMode.CLOUD)

    def test_modes_are_space_separated(self) -> None:
        skill = Skill.parse("s", "---\nmetadata:\n  opendatasci-modes: desktop cloud\n---\nB")
        assert skill.modes == frozenset(OpenDataSciMode)

    def test_unknown_mode_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            Skill.parse("s", "---\nmetadata:\n  opendatasci-modes: server\n---\nBody.")


class TestBaseSkillStore:
    async def test_mode_hides_skills_of_other_modes(self) -> None:
        store = _DictSkillStore(_DESKTOP_ONLY, mode=OpenDataSciMode.CLOUD)
        assert await store.list_skills() == {}
        assert await store.load("d") is None
        assert await store.load_file("d", "notes.md") is None

    async def test_no_mode_offers_every_skill(self) -> None:
        store = _DictSkillStore(_DESKTOP_ONLY)
        assert set(await store.list_skills()) == {"d"}
        assert await store.load("d") == _DESKTOP_ONLY
        assert await store.load_file("d", "notes.md") == SkillFile(
            skill="d", path="notes.md", content="x"
        )

    async def test_load_file_of_unknown_skill_is_none(self) -> None:
        assert await _DictSkillStore().load_file("nope", "notes.md") is None


class TestDataModels:
    def test_skill_equality(self) -> None:
        assert Skill(name="s", content="x") == Skill(name="s", description="", content="x")
        assert Skill(name="s", content="x") != Skill(name="s", content="y")

    def test_skill_file_equality(self) -> None:
        a = SkillFile(skill="s", path="p.md", content="x")
        assert a == SkillFile(skill="s", path="p.md", content="x")
        assert a != SkillFile(skill="s", path="q.md", content="x")
