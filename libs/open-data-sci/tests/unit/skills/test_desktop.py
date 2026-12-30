"""Unit tests for opendatasci.skills (Agent Skills format, DesktopSkillStore)."""

import os
import re
from pathlib import Path

import pytest

from opendatasci._utils.frontmatter import split_frontmatter
from opendatasci.configs import BUILTIN_SKILLS_DIRECTORY, OpenDataSciMode
from opendatasci.skills import Skill, SkillFile
from opendatasci.skills.desktop import DesktopSkillStore

# Built-in skills and the reference files each one bundles.
_BUILTIN_REFERENCES: dict[str, set[str]] = {
    "data-science-competitions": {
        "reconnaissance", "eda", "validation", "baseline", "feature_engineering",
        "model_development", "hyperparameter_tuning", "ensembling", "final_submission",
        "phase_wiring",
    },
    "data-science": {
        "framing_the_problem", "exploratory_analysis", "data_quality_preparation",
        "causality_confounding", "granularity_aggregation", "statistical_testing",
        "modeling_evaluation", "communicating_findings",
    },
    "deep-learning": {
        "library_stack", "when_to_use", "sklearn_mlp", "pytorch", "npu_inference", "jax_fundamentals", "flax_nnx",
        "optax", "training_loop", "architecture_selection", "regularisation_overfitting",
        "hyperparameter_tuning", "evaluation",
    },
    "machine-learning": {
        "problem_framing", "splitting_strategy", "feature_engineering_selection",
        "model_selection_complexity", "hyperparameter_tuning", "overfitting_regularisation",
        "evaluation_diagnostics", "class_imbalance", "interpretability",
        "automated_search", "automated_forecasting",
    },
    "quantitative-analysis": {
        "problem_formulation", "mathematical_statistical_foundations",
        "time_series_signal_analysis", "risk_uncertainty_quantification", "optimisation",
        "backtesting_empirical_validation", "communicating_results",
    },
    "kaggle-com": {"competitions", "datasets", "prior_editions_research"},
    "arxiv-org": {"searching", "reading_papers", "credibility"},
    "huggingface-co": {"leaderboards", "choosing_models", "datasets"},
    "github-com": {"repository_reconnaissance", "issues_and_prs", "code_and_repo_search"},
    "paperswithcode-co": {"papers_and_code", "sota_leaderboards"},
    "finance-yahoo-com": {"yfinance_basics"},
    "python-environment": {
"apps_dashboards",
"automl",
"cloud_services_aws",
"data_science_core",
"data_visualisation",
"database_connectivity",
"deep_learning",
"documents_reports",
"environment_workflow",
"explainability",
"finance",
"geospatial",
"graphs_networks",
"huggingface",
"images_audio",
"machine_learning",
"mlflow",
"natural_language",
"optimisation_simulation",
"science",
"statistics",
"time_series_forecasting",
},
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
    return await DesktopSkillStore().list_skills()


# ---------------------------------------------------------------------------
# DesktopSkillStore on custom directories
# ---------------------------------------------------------------------------


class TestDesktopSkillStore:
    async def test_skill_folder_is_loaded(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "my-skill", body="# My Skill\nDo it.\n")
        skill = await DesktopSkillStore([tmp_path]).load("my-skill")
        assert skill == Skill(
            name="my-skill", description="my-skill description", content="# My Skill\nDo it.\n"
        )

    async def test_name_is_the_folder_name(self, tmp_path: Path) -> None:
        (tmp_path / "folder-name").mkdir()
        (tmp_path / "folder-name" / "SKILL.md").write_text("---\nname: other-name\n---\nBody")
        skills = await DesktopSkillStore([tmp_path]).list_skills()
        assert list(skills) == ["folder-name"]

    async def test_missing_description_defaults_to_empty(self, tmp_path: Path) -> None:
        (tmp_path / "bare").mkdir()
        (tmp_path / "bare" / "SKILL.md").write_text("Just instructions.")
        skill = await DesktopSkillStore([tmp_path]).load("bare")
        assert skill == Skill(name="bare", description="", content="Just instructions.")

    async def test_folder_without_skill_md_is_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "not-a-skill").mkdir()
        (tmp_path / "not-a-skill" / "README.md").write_text("x")
        assert await DesktopSkillStore([tmp_path]).list_skills() == {}

    async def test_loose_files_are_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "loose.md").write_text("x")
        assert await DesktopSkillStore([tmp_path]).list_skills() == {}

    async def test_nonexistent_directory_is_empty(self, tmp_path: Path) -> None:
        assert await DesktopSkillStore([tmp_path / "missing"]).list_skills() == {}

    async def test_empty_path_list_is_empty(self) -> None:
        assert await DesktopSkillStore([]).list_skills() == {}

    async def test_unknown_skill_is_none(self, tmp_path: Path) -> None:
        assert await DesktopSkillStore([tmp_path]).load("nope") is None

    async def test_directories_are_merged(self, tmp_path: Path) -> None:
        _write_skill(tmp_path / "a", "skill-a")
        _write_skill(tmp_path / "b", "skill-b")
        skills = await DesktopSkillStore([tmp_path / "a", tmp_path / "b"]).list_skills()
        assert set(skills) == {"skill-a", "skill-b"}

    async def test_later_directory_overrides_earlier(self, tmp_path: Path) -> None:
        _write_skill(tmp_path / "a", "same", body="from a")
        _write_skill(tmp_path / "b", "same", body="from b")
        skill = await DesktopSkillStore([tmp_path / "a", tmp_path / "b"]).load("same")
        assert skill is not None and skill.content == "from b"

    async def test_user_skill_overrides_builtin(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "data-science", body="custom")
        skill = await DesktopSkillStore([BUILTIN_SKILLS_DIRECTORY, tmp_path]).load("data-science")
        assert skill is not None and skill.content == "custom"

    def test_default_paths_is_builtin(self) -> None:
        assert DesktopSkillStore()._paths == [BUILTIN_SKILLS_DIRECTORY]
        assert DesktopSkillStore(None)._paths == [BUILTIN_SKILLS_DIRECTORY]


class TestModes:
    """A store built with a mode hides the skills not available in it."""

    async def test_store_hides_skills_of_other_modes(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "everywhere")
        _write_skill(tmp_path, "desktop-only", metadata="{app-modes: desktop}")
        (tmp_path / "desktop-only" / "notes.md").write_text("Notes.")
        store = DesktopSkillStore([tmp_path], mode=OpenDataSciMode.CLOUD)
        assert set(await store.list_skills()) == {"everywhere"}
        assert await store.load("desktop-only") is None
        assert await store.load_file("desktop-only", "notes.md") is None

    async def test_store_shows_skills_of_its_mode(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "desktop-only", metadata="{app-modes: desktop}")
        store = DesktopSkillStore([tmp_path], mode=OpenDataSciMode.DESKTOP)
        assert set(await store.list_skills()) == {"desktop-only"}

    async def test_store_without_a_mode_shows_every_skill(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "desktop-only", metadata="{app-modes: desktop}")
        assert set(await DesktopSkillStore([tmp_path]).list_skills()) == {"desktop-only"}


class TestLoadFile:
    async def test_reads_a_bundled_file(self, tmp_path: Path) -> None:
        skill_dir = _write_skill(tmp_path, "s")
        (skill_dir / "references").mkdir()
        (skill_dir / "references" / "guide.md").write_text("Guide text")
        loaded = await DesktopSkillStore([tmp_path]).load_file("s", "references/guide.md")
        assert loaded == SkillFile(skill="s", path="references/guide.md", content="Guide text")

    async def test_unknown_skill_is_none(self, tmp_path: Path) -> None:
        assert await DesktopSkillStore([tmp_path]).load_file("nope", "SKILL.md") is None

    async def test_missing_file_is_none(self, tmp_path: Path) -> None:
        _write_skill(tmp_path, "s")
        assert await DesktopSkillStore([tmp_path]).load_file("s", "references/x.md") is None

    async def test_directory_is_none(self, tmp_path: Path) -> None:
        (_write_skill(tmp_path, "s") / "references").mkdir()
        assert await DesktopSkillStore([tmp_path]).load_file("s", "references") is None

    @pytest.mark.parametrize("path", ["../other/SKILL.md", "/etc/passwd", "references/../../x"])
    async def test_paths_outside_the_skill_are_refused(self, tmp_path: Path, path: str) -> None:
        _write_skill(tmp_path, "s")
        _write_skill(tmp_path, "other")
        (tmp_path / "x").write_text("secret")
        assert await DesktopSkillStore([tmp_path]).load_file("s", path) is None

    async def test_binary_file_is_none(self, tmp_path: Path) -> None:
        skill_dir = _write_skill(tmp_path, "s")
        (skill_dir / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe")
        assert await DesktopSkillStore([tmp_path]).load_file("s", "logo.png") is None

    async def test_resolves_files_in_the_overriding_directory(self, tmp_path: Path) -> None:
        for root, text in (("a", "from a"), ("b", "from b")):
            skill_dir = _write_skill(tmp_path / root, "s")
            (skill_dir / "notes.md").write_text(text)
        store = DesktopSkillStore([tmp_path / "a", tmp_path / "b"])
        loaded = await store.load_file("s", "notes.md")
        assert loaded is not None and loaded.content == "from b"


# ---------------------------------------------------------------------------
# Built-in catalog
# ---------------------------------------------------------------------------


class TestBuiltinSkills:
    async def test_catalog_has_expected_skills(self) -> None:
        assert set(await _builtin_skills()) == set(_BUILTIN_REFERENCES)

    @pytest.mark.parametrize("name", sorted(_BUILTIN_REFERENCES))
    def test_bundled_references_are_expected(self, name: str) -> None:
        references = BUILTIN_SKILLS_DIRECTORY / name / "references"
        assert {p.stem for p in references.glob("*.md")} == _BUILTIN_REFERENCES[name]

    async def test_contents_are_meaningful(self) -> None:
        for name, skill in (await _builtin_skills()).items():
            assert len(skill.content) > 200, f"'{name}' content is suspiciously short"

    async def test_references_carry_no_legacy_metadata(self) -> None:
        for path in BUILTIN_SKILLS_DIRECTORY.glob("*/references/*.md"):
            text = path.read_text()
            assert "parent domain" not in text, path
            assert len(text.strip()) > 100, path

    async def test_no_legacy_qualified_names_remain(self) -> None:
        for path in BUILTIN_SKILLS_DIRECTORY.rglob("*.md"):
            assert "::" not in path.read_text(), path


async def test_builtin_skills_available_in_each_mode() -> None:
    desktop = await DesktopSkillStore(mode=OpenDataSciMode.DESKTOP).list_skills()
    assert desktop.keys() == _BUILTIN_REFERENCES.keys()
    # The cloud gets only those that need neither the web nor the desktop's Python environment.
    cloud = await DesktopSkillStore(mode=OpenDataSciMode.CLOUD).list_skills()
    assert cloud.keys() == {"data-science", "machine-learning", "quantitative-analysis"}


def test_every_skill_mentioned_by_another_exists() -> None:
    # "the `x` skill", "`x`/`y` skills", "See `x`" and the like.
    pattern = re.compile(
        r"((?:`[a-z][a-z0-9-]+`(?:/|, | and ))*`[a-z][a-z0-9-]+`)(?:'s)? skills?\b"
    )
    for path in BUILTIN_SKILLS_DIRECTORY.rglob("*.md"):
        for mention in pattern.findall(path.read_text()):
            for name in re.findall(r"`([a-z0-9-]+)`", mention):
                assert name in _BUILTIN_REFERENCES, (path, name)


class TestExperimentTrackingGuidance:
    """Modelling skills point the agent at MLflow tracking, set up via python-environment."""

    @pytest.mark.parametrize(
        "path",
        [
            "machine-learning/references/hyperparameter_tuning.md",
            "machine-learning/references/model_selection_complexity.md",
            "deep-learning/references/training_loop.md",
            "deep-learning/references/hyperparameter_tuning.md",
            "data-science-competitions/references/reconnaissance.md",
            "data-science-competitions/references/baseline.md",
        ],
    )
    def test_reference_covers_experiment_tracking(self, path: str) -> None:
        text = (BUILTIN_SKILLS_DIRECTORY / path).read_text()
        assert "mlflow" in text.lower()
        assert "python-environment" in text

    def test_every_trusted_package_is_documented(self) -> None:
        from opendatasci.python_env.requirements import TRUSTED_PACKAGES

        docs = "\n".join(
            p.read_text().lower()
            for p in (BUILTIN_SKILLS_DIRECTORY / "python-environment").rglob("*.md")
        )
        assert [name for name in sorted(TRUSTED_PACKAGES) if name not in docs] == []


_PYTHON_ENVIRONMENT_REFERENCES = BUILTIN_SKILLS_DIRECTORY / "python-environment" / "references"
_LIBRARY_REFERENCES = (
    "apps_dashboards",
    "automl",
    "cloud_services_aws",
    "data_science_core",
    "data_visualisation",
    "database_connectivity",
    "deep_learning",
    "documents_reports",
    "explainability",
    "finance",
    "geospatial",
    "graphs_networks",
    "huggingface",
    "images_audio",
    "machine_learning",
    "natural_language",
    "optimisation_simulation",
    "science",
    "statistics",
    "time_series_forecasting",
)


class TestAutoML:
    """AutoML is part of the machine-learning skill; python-environment lists its libraries."""

    @pytest.mark.parametrize("package", ["flaml", "statsforecast"])
    def test_its_libraries_are_documented(self, package: str) -> None:
        assert (
            f"- Package: `{package}`" in (_PYTHON_ENVIRONMENT_REFERENCES / "automl.md").read_text()
        )

    def test_flaml_is_never_installed_with_its_automl_extra(self) -> None:
        # flaml[automl] pins xgboost below 3, which would downgrade a shared environment.
        for path in BUILTIN_SKILLS_DIRECTORY.rglob("*.md"):
            assert 'install_from_pypi(["flaml[automl]"' not in path.read_text(), path
        text = (_PYTHON_ENVIRONMENT_REFERENCES / "automl.md").read_text()
        assert "xgboost" in text and "`flaml[automl]`" in text


class TestDeepLearningSkill:
    """The framework depends on the machine's accelerator, so that choice comes first."""

    def test_the_framework_choice_is_in_the_main_file(self) -> None:
        text = (BUILTIN_SKILLS_DIRECTORY / "deep-learning" / "SKILL.md").read_text()
        choice = text.split("## Choosing the Framework")[1].split("\n## ")[0]
        assert "PyTorch, on device `mps`" in choice


class TestPythonEnvironmentSkill:
    """Desktop-only: the cloud sandbox brings its own packages."""

    async def test_skill_md_and_references_point_at_each_other(self) -> None:
        store = DesktopSkillStore([BUILTIN_SKILLS_DIRECTORY])
        skill = await store.load("python-environment")
        assert skill is not None
        pointers = set(re.findall(r"^- file: (\S+)$", skill.content, flags=re.MULTILINE))
        assert pointers == {
            f"references/{name}.md"
            for name in (*_LIBRARY_REFERENCES, "environment_workflow", "mlflow")
        }
        for pointer in pointers:
            assert await store.load_file("python-environment", pointer) is not None

    def test_sections_are_in_alphabetical_order(self) -> None:
        text = (BUILTIN_SKILLS_DIRECTORY / "python-environment" / "SKILL.md").read_text()
        sections = re.findall(r"^## (.+)$", text, flags=re.MULTILINE)
        assert sections == sorted(sections, key=str.lower)

    @pytest.mark.parametrize("reference", _LIBRARY_REFERENCES)
    def test_every_library_has_its_package_docs_and_extras(self, reference: str) -> None:
        text = (_PYTHON_ENVIRONMENT_REFERENCES / f"{reference}.md").read_text()
        entries = re.split(r"^### ", text, flags=re.MULTILINE)[1:]
        assert entries
        for entry in entries:
            name = entry.splitlines()[0]
            assert re.search(r"^- When: \S", entry, flags=re.MULTILINE), name
            assert re.search(r"^- Package: `[a-z0-9-]+`", entry, flags=re.MULTILINE), name
            assert re.search(r"^- Docs: https://\S+$", entry, flags=re.MULTILINE), name
            assert re.search(r"^- Popular extras: \S", entry, flags=re.MULTILINE), name

    def test_entries_say_which_packages_need_approval(self) -> None:
        from opendatasci.python_env.requirements import TRUSTED_PACKAGES

        entries = [
            entry
            for reference in _LIBRARY_REFERENCES
            for entry in re.findall(
                r"^- Package: `([a-z0-9-]+)`(.*)$",
                (_PYTHON_ENVIRONMENT_REFERENCES / f"{reference}.md").read_text(),
                flags=re.MULTILINE,
            )
        ]
        assert sorted(TRUSTED_PACKAGES - {name for name, _ in entries}) == []
        for name, rest in entries:
            assert ("needs approval" in rest) == (name not in TRUSTED_PACKAGES), name

    def test_frontmatter_conforms(self) -> None:
        meta, body = split_frontmatter(
            (BUILTIN_SKILLS_DIRECTORY / "python-environment" / "SKILL.md").read_text()
        )
        assert set(meta) <= _SPEC_FIELDS
        assert meta["name"] == "python-environment"
        assert 1 <= len(meta["description"]) <= 1024
        assert body.strip()


class TestBuiltinSpecConformance:
    """Every built-in skill conforms to the Agent Skills specification."""

    @pytest.mark.parametrize("name", sorted(_BUILTIN_REFERENCES))
    def test_frontmatter_conforms(self, name: str) -> None:
        meta, body = split_frontmatter((BUILTIN_SKILLS_DIRECTORY / name / "SKILL.md").read_text())
        assert set(meta) <= _SPEC_FIELDS
        assert meta["name"] == name
        assert _SPEC_NAME.match(name) and len(name) <= 64
        assert isinstance(meta["description"], str)
        assert 1 <= len(meta["description"]) <= 1024
        assert body.strip()

    @pytest.mark.parametrize("name", sorted(_BUILTIN_REFERENCES))
    async def test_skill_md_and_references_point_at_each_other(self, name: str) -> None:
        skill = await DesktopSkillStore().load(name)
        assert skill is not None
        pointers = set(re.findall(r"^- file: (\S+)$", skill.content, flags=re.MULTILINE))
        expected = {f"references/{stem}.md" for stem in _BUILTIN_REFERENCES[name]}
        assert pointers == expected
        for pointer in pointers:
            assert await DesktopSkillStore().load_file(name, pointer) is not None


@pytest.mark.parametrize(
    "contents",
    [
        "---\nname: bad\ndescription: résumé\n---\nx".encode("latin-1"),
        b"---\nname: bad\ndescription: x\nmetadata:\n  app-modes: laptop\n---\nx",
    ],
    ids=["not UTF-8", "unknown mode"],
)
async def test_a_skill_that_cannot_be_read_leaves_the_others(
    contents: bytes, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_skill(tmp_path, "good")
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "SKILL.md").write_bytes(contents)
    store = DesktopSkillStore([tmp_path])
    assert list(await store.list_skills()) == ["good"]
    assert await store.load("bad") is None
    assert "Skill 'bad' left out" in caplog.text


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads any file")
async def test_a_skill_file_without_read_permission_is_left_out(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_skill(tmp_path, "good")
    _write_skill(tmp_path, "locked")
    (tmp_path / "locked" / "SKILL.md").chmod(0)
    assert [skill.name for skill in await DesktopSkillStore(tmp_path).list_skills()] == ["good"]
    assert "Skill 'locked' left out" in caplog.text
