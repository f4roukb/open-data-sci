"""Unit tests for opendatasci.config.OpenDataSciConfig."""

import re
from pathlib import Path

import pytest
import yaml
from pydantic_core import ValidationError

from opendatasci.configs import (
    BUILTIN_SKILLS_DIRECTORY,
    DEFAULT_MODEL,
    DEFAULT_SECONDARY_MODEL,
    OpenDataSciConfig,
    OpenDataSciMode,
)
from opendatasci.tools.mcp import MCPServerSpec

# ---------------------------------------------------------------------------
# Basic construction and defaults
# ---------------------------------------------------------------------------


class TestAgentConfigDefaults:
    def test_default_autocompaction_threshold_is_250k(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("AUTOCOMPACTION_THRESHOLD", raising=False)
        assert OpenDataSciConfig().autocompaction_threshold == 250_000

    def test_default_provider_is_anthropic(self) -> None:
        assert OpenDataSciConfig().provider == "anthropic"

    def test_default_model_is_anthropic_provider_default(self) -> None:
        assert OpenDataSciConfig().model == DEFAULT_MODEL["anthropic"]

    def test_default_secondary_provider_is_anthropic(self) -> None:
        assert OpenDataSciConfig().secondary_provider == "anthropic"

    def test_default_secondary_model_is_anthropic_provider_default(self) -> None:
        assert OpenDataSciConfig().secondary_model == DEFAULT_SECONDARY_MODEL["anthropic"]

    def test_resolved_model_falls_back_to_provider_default(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic")
        assert cfg.model == DEFAULT_MODEL["anthropic"]

    def test_resolved_model_uses_explicit_value(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic", model="claude-opus-5-5")
        assert cfg.model == "claude-opus-5-5"


# ---------------------------------------------------------------------------
# secondary_provider resolution
# ---------------------------------------------------------------------------


class TestResolvedSecondaryModelProvider:
    def test_defaults_to_anthropic_whatever_the_main_provider(self) -> None:
        cfg = OpenDataSciConfig(provider="openai")
        assert cfg.secondary_provider == "anthropic"
        assert cfg.secondary_model == DEFAULT_SECONDARY_MODEL["anthropic"]

    def test_uses_explicit_secondary_provider(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic", secondary_provider="openai")
        assert cfg.secondary_provider == "openai"

    def test_resolved_secondary_model_uses_config_default(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic", secondary_provider="openai")
        assert cfg.secondary_model == DEFAULT_SECONDARY_MODEL["openai"]

    def test_resolved_secondary_model_uses_explicit_secondary_model(self) -> None:
        cfg = OpenDataSciConfig(
            provider="anthropic",
            secondary_provider="openai",
            secondary_model="gpt-6-luna",
        )
        assert cfg.secondary_model == "gpt-6-luna"

    def test_explicit_secondary_model_keeps_the_default_secondary_provider(self) -> None:
        cfg = OpenDataSciConfig(
            provider="openai", model="gpt-6.2-astra", secondary_model="gpt-6-luna"
        )
        assert cfg.secondary_provider == "anthropic"
        assert cfg.secondary_model == "gpt-6-luna"

    @pytest.mark.parametrize(
        "main_provider,secondary_provider",
        [
            ("anthropic", "openai"),
            ("openai", "anthropic"),
            ("anthropic", "gemini"),
            ("bedrock", "openai"),
        ],
    )
    def test_cross_provider_pairs(self, main_provider: str, secondary_provider: str) -> None:
        cfg = OpenDataSciConfig(provider=main_provider, secondary_provider=secondary_provider)  # type: ignore[arg-type]
        assert cfg.secondary_provider == secondary_provider
        assert cfg.model == DEFAULT_MODEL[main_provider]
        assert cfg.secondary_model == DEFAULT_SECONDARY_MODEL[secondary_provider]

    def test_explicit_model_is_kept_for_any_provider(self) -> None:
        cfg = OpenDataSciConfig(provider="bedrock", model="custom-model-id")
        assert cfg.model == "custom-model-id"

    def test_env_model_is_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PROVIDER", "gemini")
        monkeypatch.setenv("MODEL", "gemini-custom")
        cfg = OpenDataSciConfig()
        assert (cfg.provider, cfg.model) == ("gemini", "gemini-custom")


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


class TestAgentConfigValidation:
    def test_invalid_provider_raises(self) -> None:
        with pytest.raises(ValidationError):
            OpenDataSciConfig(provider="nonexistent")  # type: ignore[arg-type]

    def test_invalid_secondary_provider_raises(self) -> None:
        with pytest.raises(ValidationError):
            OpenDataSciConfig(secondary_provider="nonexistent")  # type: ignore[arg-type]

    def test_valid_providers_do_not_raise(self) -> None:
        for provider in DEFAULT_MODEL:
            OpenDataSciConfig(provider=provider)  # type: ignore[arg-type]

    def test_valid_secondary_providers_do_not_raise(self) -> None:
        for provider in DEFAULT_MODEL:
            OpenDataSciConfig(secondary_provider=provider)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# from_yaml
# ---------------------------------------------------------------------------


class TestAgentConfigFromYaml:
    def test_loads_provider_and_model(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("provider: openai\nmodel: gpt-6.2-sol\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.provider == "openai"
        assert cfg.model == "gpt-6.2-sol"

    def test_loads_secondary_provider(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text(
            "provider: anthropic\nsecondary_provider: openai\nsecondary_model: gpt-6-luna\n"
        )
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.secondary_provider == "openai"
        assert cfg.secondary_model == "gpt-6-luna"

    def test_loads_scalar_fields(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("worker_timeout_seconds: 120\nname: TestBot\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.worker_timeout_seconds == 120
        assert cfg.name == "TestBot"

    def test_removed_temperature_key_is_ignored(self, tmp_path: Path) -> None:
        # Older config files may still carry primary_temperature; it must not break loading.
        f = tmp_path / "cfg.yaml"
        f.write_text("primary_temperature: 0.5\nname: TestBot\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.name == "TestBot"
        assert not hasattr(cfg, "primary_temperature")

    def test_loads_list_fields(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text(
            "mcp_servers:\n"
            "  - name: a\n"
            "    url: http://localhost:1234\n"
            "  - name: b\n"
            "    url: http://localhost:5678\n"
            "    transport: sse\n"
        )
        cfg = OpenDataSciConfig.from_yaml(f)
        assert [s.name for s in cfg.mcp_servers] == ["a", "b"]
        assert [s.url for s in cfg.mcp_servers] == [
            "http://localhost:1234",
            "http://localhost:5678",
        ]
        assert cfg.mcp_servers[1].transport == "sse"

    def test_loads_database_connections(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("database_connections:\n  sales: postgresql+psycopg://u:p@h/db\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.database_connections == {"sales": "postgresql+psycopg://u:p@h/db"}

    def test_database_connections_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_CONNECTIONS", '{"sales": "postgresql://h/db"}')
        assert OpenDataSciConfig().database_connections == {"sales": "postgresql://h/db"}

    def test_empty_yaml_yields_defaults(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.provider == "anthropic"
        assert cfg.model == DEFAULT_MODEL["anthropic"]

    def test_accepts_path_object(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("provider: openai\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.provider == "openai"

    def test_accepts_string_path(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("provider: openai\n")
        cfg = OpenDataSciConfig.from_yaml(str(f))
        assert cfg.provider == "openai"

    def test_unknown_keys_are_ignored(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("provider: anthropic\nunknown_field: oops\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.provider == "anthropic"
        assert not hasattr(cfg, "unknown_field")

    def test_non_mapping_yaml_raises_value_error(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("- item1\n- item2\n")
        with pytest.raises(ValueError, match="must be a mapping"):
            OpenDataSciConfig.from_yaml(f)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            OpenDataSciConfig.from_yaml(tmp_path / "does_not_exist.yaml")

    def test_invalid_provider_in_yaml_raises(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("provider: bogus\n")
        with pytest.raises(ValidationError):
            OpenDataSciConfig.from_yaml(f)

    def test_worker_timeout_none_preserved(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("worker_timeout_seconds: null\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.worker_timeout_seconds is None


# ---------------------------------------------------------------------------
# Skills directory fields
# ---------------------------------------------------------------------------


class TestSkillsDirectoryConfig:
    def test_skills_directory_defaults_to_none(self) -> None:
        assert OpenDataSciConfig().skills_directory is None

    def test_builtin_skills_directory_defaults_to_bundled_path(self) -> None:
        cfg = OpenDataSciConfig()
        assert cfg.builtin_skills_directory == BUILTIN_SKILLS_DIRECTORY
        assert cfg.builtin_skills_directory.is_dir()

    def test_skills_directory_accepts_path(self, tmp_path: Path) -> None:
        cfg = OpenDataSciConfig(skills_directory=tmp_path)
        assert cfg.skills_directory == tmp_path

    def test_builtin_skills_directory_accepts_custom_path(self, tmp_path: Path) -> None:
        cfg = OpenDataSciConfig(builtin_skills_directory=tmp_path)
        assert cfg.builtin_skills_directory == tmp_path

    def test_from_yaml_loads_skills_directory(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / "custom_skills"
        skills_dir.mkdir()
        f = tmp_path / "cfg.yaml"
        f.write_text(f"skills_directory: {skills_dir.as_posix()}\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.skills_directory == skills_dir

    def test_from_yaml_loads_builtin_skills_directory(self, tmp_path: Path) -> None:
        custom_builtin = tmp_path / "builtin"
        custom_builtin.mkdir()
        f = tmp_path / "cfg.yaml"
        f.write_text(f"builtin_skills_directory: {custom_builtin.as_posix()}\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.builtin_skills_directory == custom_builtin


class TestOpenDataSciMode:
    def test_values_are_the_plain_words(self) -> None:
        assert [mode.value for mode in OpenDataSciMode] == ["desktop", "cloud"]

    def test_is_not_a_config_setting(self, tmp_path) -> None:
        # The skill store says which mode it serves; old config files still load.
        f = tmp_path / "cfg.yaml"
        f.write_text("opendatasci_mode: cloud\n")
        assert not hasattr(OpenDataSciConfig.from_yaml(f), "opendatasci_mode")


class TestDeepLearning:
    def test_off_by_default(self) -> None:
        assert OpenDataSciConfig().deep_learning is False

    def test_reads_the_environment_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEP_LEARNING", "true")
        assert OpenDataSciConfig().deep_learning is True


# ---------------------------------------------------------------------------
# examples/configs: every field shown, set only to its default
# ---------------------------------------------------------------------------

_EXAMPLE_CONFIGS = sorted(
    (Path(__file__).parents[2] / "examples" / "configs").glob("config_*.yaml")
)
# What an example may set to something other than the default: its provider
# and models, and a lower compaction threshold for small local models.
_EXAMPLE_CHOICES = {
    "provider",
    "model",
    "secondary_provider",
    "secondary_model",
    "autocompaction_threshold",
}


def _shown_keys(path: Path) -> set[str]:
    """The keys *path* sets or shows commented out (``# key:``), at any depth."""
    return set(re.findall(r"^[#\s-]*([a-z_]+):", path.read_text(), flags=re.MULTILINE))


@pytest.mark.parametrize("path", _EXAMPLE_CONFIGS, ids=lambda p: p.stem)
class TestExampleConfigs:
    def test_shows_every_field(self, path: Path) -> None:
        missing = set(OpenDataSciConfig.model_fields) - _shown_keys(path)
        assert not missing, f"{path.name} does not show {sorted(missing)}"

    def test_shows_every_mcp_server_field(self, path: Path) -> None:
        missing = set(MCPServerSpec.model_fields) - {"transport"} - _shown_keys(path)
        assert "transport" in _shown_keys(path) or "type" in _shown_keys(path)
        assert not missing, f"{path.name} does not show {sorted(missing)}"

    def test_sets_defaults_except_its_choices(self, path: Path) -> None:
        data = yaml.safe_load(path.read_text())
        config = OpenDataSciConfig.from_yaml(path)
        for key in set(data) - _EXAMPLE_CHOICES:
            default = OpenDataSciConfig.model_fields[key].get_default(call_default_factory=True)
            assert getattr(config, key) == default, f"{path.name}: {key}"

    def test_provider_is_the_one_in_its_name(self, path: Path) -> None:
        assert OpenDataSciConfig.from_yaml(path).provider == path.stem.removeprefix("config_")
