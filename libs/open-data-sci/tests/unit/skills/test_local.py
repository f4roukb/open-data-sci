"""Unit tests for opendatasci.skills (Agent Skills format, LocalSkillStore)."""

import re
from pathlib import Path

import pytest

from opendatasci._utils.frontmatter import split_frontmatter
from opendatasci.skills import Skill, SkillFile
from opendatasci.skills.local import _BUILTIN_SKILLS_DIRECTORY, SKILL_LABELS, LocalSkillStore

# Built-in skills and the reference files each one bundles.
_BUILTIN_REFERENCES: dict[str, set[str]] = {
    "competitive-data-science": {
        "reconnaissance", "eda", "validation", "baseline", "feature_engineering",
        "model_development", "hyperparameter_tuning", "ensembling", "final_submission",
        "phase_wiring",
    },
    "data-science": {
        "framing_the_problem", "exploratory_analysis", "data_quality_preparation",
        "causality_confounding", "granularity_aggregation", "statistical_testing",
        "modeling_evaluation", "communicating_findings",
    },
    "data-science-education": {
        "diagnosing_understanding", "building_intuition", "structuring_explanations",
        "worked_examples_code", "calibrating_depth", "feedback_correction",
        "connecting_concepts",
    },
    "deep-learning": {
        "library_stack", "when_to_use", "sklearn_mlp", "jax_fundamentals", "flax_nnx",
        "optax", "training_loop", "architecture_selection", "regularisation_overfitting",
        "hyperparameter_tuning", "evaluation",
    },
    "machine-learning": {
        "problem_framing", "splitting_strategy", "feature_engineering_selection",
        "model_selection_complexity", "hyperparameter_tuning", "overfitting_regularisation",
        "evaluation_diagnostics", "class_imbalance", "interpretability",
    },
    "python-environment": {"environment_workflow", "mlflow", "library_directory"},
    "quantitative-analysis": {
        "problem_formulation", "mathematical_statistical_foundations",
        "time_series_signal_analysis", "risk_uncertainty_quantification", "optimisation",
        "backtesting_empirical_validation", "communicating_results",
    },
    "kaggle-com": {"competitions", "datasets", "prior_editions_research"},
    "arxiv-org": {"searching", "reading_papers", "credibility"},
    "huggingface-co": {"leaderboards"},
    "github-com": {"repository_reconnaissance", "issues_and_prs", "code_and_repo_search"},
    "paperswithcode-com": {"sota_leaderboards"},
    "finance-yahoo-com": {"yfinance_basics"},
}  # fmt: skip

# Agent Skills specification (https://agentskills.io/specification).
_SPEC_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SPEC_FIELDS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}


def _write_skill(root: Path, name: str, body: str = "Body.", **frontmatter: str) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    fields = {"name": name, "description": f"{name} description", **frontmatter}
    header = "".join(f"{key}: {value}\n" for key, value in fields.items())
    (skill_dir / "SKILL.md").write_text(f"---\n{header}---\n{body}")
    return skill_dir


async def _builtin_skills() -> dict[str, Skill]:
    return await LocalSkillStore().list_skills()


# ---------------------------------------------------------------------------
# LocalSkillStore on custom directories
# ---------------------------------------------------------------------------


class TestLocalSkillStore:
    async def test_skill_folder_is_loaded(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "my-skill", body="# My Skill\nDo it.\n")
        skill = await LocalSkillStore([tmp_path]).load("my-skill")
        assert skill == Skill(
            name="my-skill", description="my-skill description", content="# My Skill\nDo it.\n"
        )

    async def test_name_is_the_folder_name(self, tmp_path: Path) -> None:
        (tmp_path / "folder-name").mkdir()
        (tmp_path / "folder-name" / "SKILL.md").write_text("---\nname: other-name\n---\nBody")
        skills = await LocalSkillStore([tmp_path]).list_skills()
        assert list(skills) == ["folder-name"]

    async def test_missing_description_defaults_to_empty(self, tmp_path: Path) -> None:
        (tmp_path / "bare").mkdir()
        (tmp_path / "bare" / "SKILL.md").write_text("Just instructions.")
        skill = await LocalSkillStore([tmp_path]).load("bare")
        assert skill == Skill(name="bare", description="", content="Just instructions.")

    async def test_folder_without_skill_md_is_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "not-a-skill").mkdir()
        (tmp_path / "not-a-skill" / "README.md").write_text("x")
        assert await LocalSkillStore([tmp_path]).list_skills() == {}

    async def test_loose_files_are_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "loose.md").write_text("x")
        assert await LocalSkillStore([tmp_path]).list_skills() == {}

    async def test_nonexistent_directory_is_empty(self, tmp_path: Path) -> None:
        assert await LocalSkillStore([tmp_path / "missing"]).list_skills() == {}

    async def test_empty_path_list_is_empty(self) -> None:
        assert await LocalSkillStore([]).list_skills() == {}

    async def test_unknown_skill_is_none(self, tmp_path: Path) -> None:
        assert await LocalSkillStore([tmp_path]).load("nope") is None

    async def test_directories_are_merged(self, tmp_path: Path) -> None:
        _write_skill(tmp_path / "a", "skill-a")
        _write_skill(tmp_path / "b", "skill-b")
        skills = await LocalSkillStore([tmp_path / "a", tmp_path / "b"]).list_skills()
        assert set(skills) == {"skill-a", "skill-b"}

    async def test_later_directory_overrides_earlier(self, tmp_path: Path) -> None:
        _write_skill(tmp_path / "a", "same", body="from a")
        _write_skill(tmp_path / "b", "same", body="from b")
        skill = await LocalSkillStore([tmp_path / "a", tmp_path / "b"]).load("same")
        assert skill is not None and skill.content == "from b"

    async def test_user_skill_overrides_builtin(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "data-science", body="custom")
        skill = await LocalSkillStore([_BUILTIN_SKILLS_DIRECTORY, tmp_path]).load("data-science")
        assert skill is not None and skill.content == "custom"

    def test_default_paths_is_builtin(self) -> None:
        assert LocalSkillStore()._paths == [_BUILTIN_SKILLS_DIRECTORY]
        assert LocalSkillStore(None)._paths == [_BUILTIN_SKILLS_DIRECTORY]


class TestLoadFile:
    async def test_reads_a_bundled_file(self, tmp_path: Path) -> None:
        skill_dir = _write_skill(tmp_path, "s")
        (skill_dir / "references").mkdir()
        (skill_dir / "references" / "guide.md").write_text("Guide text")
        loaded = await LocalSkillStore([tmp_path]).load_file("s", "references/guide.md")
        assert loaded == SkillFile(skill="s", path="references/guide.md", content="Guide text")

    async def test_unknown_skill_is_none(self, tmp_path: Path) -> None:
        assert await LocalSkillStore([tmp_path]).load_file("nope", "SKILL.md") is None

    async def test_missing_file_is_none(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "s")
        assert await LocalSkillStore([tmp_path]).load_file("s", "references/x.md") is None

    async def test_directory_is_none(self, tmp_path: Path) -> None:
        (_write_skill(tmp_path, "s") / "references").mkdir()
        assert await LocalSkillStore([tmp_path]).load_file("s", "references") is None

    @pytest.mark.parametrize("path", ["../other/SKILL.md", "/etc/passwd", "references/../../x"])
    async def test_paths_outside_the_skill_are_refused(self, tmp_path: Path, path: str) -> None:
        _write_skill(tmp_path, "s")
        _write_skill(tmp_path, "other")
        (tmp_path / "x").write_text("secret")
        assert await LocalSkillStore([tmp_path]).load_file("s", path) is None

    async def test_binary_file_is_none(self, tmp_path: Path) -> None:
        skill_dir = _write_skill(tmp_path, "s")
        (skill_dir / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
        assert await LocalSkillStore([tmp_path]).load_file("s", "logo.png") is None

    async def test_resolves_files_in_the_overriding_directory(self, tmp_path: Path) -> None:
        for root, text in (("a", "from a"), ("b", "from b")):
            skill_dir = _write_skill(tmp_path / root, "s")
            (skill_dir / "notes.md").write_text(text)
        store = LocalSkillStore([tmp_path / "a", tmp_path / "b"])
        loaded = await store.load_file("s", "notes.md")
        assert loaded is not None and loaded.content == "from b"


class TestDataModels:
    def test_skill_equality(self) -> None:
        assert Skill(name="s", content="x") == Skill(name="s", description="", content="x")
        assert Skill(name="s", content="x") != Skill(name="s", content="y")

    def test_skill_file_equality(self) -> None:
        a = SkillFile(skill="s", path="p.md", content="x")
        assert a == SkillFile(skill="s", path="p.md", content="x")
        assert a != SkillFile(skill="s", path="q.md", content="x")


# ---------------------------------------------------------------------------
# Built-in catalog
# ---------------------------------------------------------------------------


class TestBuiltinSkills:
    async def test_catalog_has_expected_skills(self) -> None:
        assert set(await _builtin_skills()) == set(_BUILTIN_REFERENCES)

    @pytest.mark.parametrize("name", sorted(_BUILTIN_REFERENCES))
    def test_bundled_references_are_expected(self, name: str) -> None:
        references = _BUILTIN_SKILLS_DIRECTORY / name / "references"
        assert {p.stem for p in references.glob("*.md")} == _BUILTIN_REFERENCES[name]

    async def test_every_builtin_has_a_label(self) -> None:
        assert set(await _builtin_skills()) <= set(SKILL_LABELS)
        assert all(SKILL_LABELS.values())

    async def test_contents_are_meaningful(self) -> None:
        for name, skill in (await _builtin_skills()).items():
            assert len(skill.content) > 200, f"'{name}' content is suspiciously short"

    async def test_references_carry_no_legacy_metadata(self) -> None:
        for path in _BUILTIN_SKILLS_DIRECTORY.glob("*/references/*.md"):
            text = path.read_text()
            assert "parent domain" not in text, path
            assert len(text.strip()) > 100, path

    async def test_no_legacy_qualified_names_remain(self) -> None:
        for path in _BUILTIN_SKILLS_DIRECTORY.rglob("*.md"):
            assert "::" not in path.read_text(), path


class TestExperimentTrackingGuidance:
    """Modelling skills point the agent at MLflow tracking, set up via python-environment."""

    @pytest.mark.parametrize(
        "path",
        [
            "machine-learning/references/hyperparameter_tuning.md",
            "machine-learning/references/model_selection_complexity.md",
            "deep-learning/references/training_loop.md",
            "deep-learning/references/hyperparameter_tuning.md",
            "competitive-data-science/references/reconnaissance.md",
            "competitive-data-science/references/baseline.md",
        ],
    )
    def test_reference_covers_experiment_tracking(self, path: str) -> None:
        text = (_BUILTIN_SKILLS_DIRECTORY / path).read_text()
        assert "mlflow" in text.lower()
        assert "python-environment" in text

    def test_every_trusted_package_is_documented(self) -> None:
        from opendatasci.environment.requirements import TRUSTED_PACKAGES

        docs = "\n".join(
            p.read_text().lower()
            for p in (_BUILTIN_SKILLS_DIRECTORY / "python-environment").rglob("*.md")
        )
        assert [name for name in sorted(TRUSTED_PACKAGES) if name not in docs] == []


class TestBuiltinSpecConformance:
    """Every built-in skill conforms to the Agent Skills specification."""

    @pytest.mark.parametrize("name", sorted(_BUILTIN_REFERENCES))
    def test_frontmatter_conforms(self, name: str) -> None:
        meta, body = split_frontmatter((_BUILTIN_SKILLS_DIRECTORY / name / "SKILL.md").read_text())
        assert set(meta) <= _SPEC_FIELDS
        assert meta["name"] == name
        assert _SPEC_NAME.match(name) and len(name) <= 64
        assert isinstance(meta["description"], str)
        assert 1 <= len(meta["description"]) <= 1024
        assert body.strip()

    @pytest.mark.parametrize("name", sorted(_BUILTIN_REFERENCES))
    async def test_skill_md_and_references_point_at_each_other(self, name: str) -> None:
        skill = await LocalSkillStore().load(name)
        assert skill is not None
        pointers = set(re.findall(r"^- file: (\S+)$", skill.content, flags=re.MULTILINE))
        expected = {f"references/{stem}.md" for stem in _BUILTIN_REFERENCES[name]}
        assert pointers == expected
        for pointer in pointers:
            assert await LocalSkillStore().load_file(name, pointer) is not None
