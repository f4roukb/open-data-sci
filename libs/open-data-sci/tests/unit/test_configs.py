"""Unit tests for opendatasci.config.OpenDataSciConfig."""

import re
from pathlib import Path

import pytest
import yaml
from pydantic import SecretStr
from pydantic_core import ValidationError

from opendatasci.configs import (
    BUILTIN_SKILLS_DIRECTORY,
    DesktopConfig,
    OpenDataSciConfig,
    OpenDataSciMode,
    OperatingSystem,
)
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.entities.providers import PROVIDER_SPECS, Provider

# ---------------------------------------------------------------------------
# Basic construction and defaults
# ---------------------------------------------------------------------------


class TestAgentConfigDefaults:
    def test_default_autocompaction_threshold_is_250k(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENDATASCI_AUTOCOMPACTION_THRESHOLD", raising=False)
        assert OpenDataSciConfig().autocompaction_threshold == 250_000

    def test_default_provider_is_anthropic(self) -> None:
        assert OpenDataSciConfig().provider == "anthropic"

    def test_default_model_is_anthropic_provider_default(self) -> None:
        assert OpenDataSciConfig().model == PROVIDER_SPECS["anthropic"].default_model

    def test_default_secondary_provider_is_anthropic(self) -> None:
        assert OpenDataSciConfig().secondary_provider == "anthropic"

    def test_default_secondary_model_is_anthropic_provider_default(self) -> None:
        assert (
            OpenDataSciConfig().secondary_model
            == PROVIDER_SPECS["anthropic"].default_secondary_model
        )

    def test_resolved_model_falls_back_to_provider_default(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic")
        assert cfg.model == PROVIDER_SPECS["anthropic"].default_model

    def test_resolved_model_uses_explicit_value(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic", model="claude-opus-5-5")
        assert cfg.model == "claude-opus-5-5"


# ---------------------------------------------------------------------------
# secondary_provider resolution
# ---------------------------------------------------------------------------


class TestResolvedSecondaryModelProvider:
    @pytest.mark.parametrize("provider", Provider)
    def test_defaults_to_the_main_provider(self, provider: Provider) -> None:
        cfg = OpenDataSciConfig(provider=provider)
        assert cfg.secondary_provider == provider
        assert cfg.secondary_model == PROVIDER_SPECS[provider].default_secondary_model

    def test_uses_explicit_secondary_provider(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic", secondary_provider="openai")
        assert cfg.secondary_provider == "openai"

    def test_resolved_secondary_model_uses_config_default(self) -> None:
        cfg = OpenDataSciConfig(provider="anthropic", secondary_provider="openai")
        assert cfg.secondary_model == PROVIDER_SPECS["openai"].default_secondary_model

    def test_resolved_secondary_model_uses_explicit_secondary_model(self) -> None:
        cfg = OpenDataSciConfig(
            provider="anthropic",
            secondary_provider="openai",
            secondary_model="gpt-6-luna",
        )
        assert cfg.secondary_model == "gpt-6-luna"

    def test_explicit_secondary_model_is_the_main_providers(self) -> None:
        cfg = OpenDataSciConfig(
            provider="openai", model="gpt-6.2-astra", secondary_model="gpt-6-luna"
        )
        assert cfg.secondary_provider == "openai"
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
        assert cfg.model == PROVIDER_SPECS[main_provider].default_model
        assert cfg.secondary_model == PROVIDER_SPECS[secondary_provider].default_secondary_model

    @pytest.mark.parametrize("region", ["eu-west-1", "eu-central-1"])
    def test_bedrock_defaults_stay_in_the_eu_in_an_eu_region(self, region: str) -> None:
        cfg = OpenDataSciConfig(provider="bedrock", aws_region=region)
        assert cfg.model == "eu.anthropic.claude-opus-5-5"
        assert cfg.secondary_model == "eu.anthropic.claude-haiku-5-5"

    def test_bedrock_defaults_in_a_us_region(self) -> None:
        cfg = OpenDataSciConfig(provider="bedrock", aws_region="us-west-2")
        assert cfg.model == "us.anthropic.claude-opus-5-6"
        assert cfg.secondary_model == "us.anthropic.claude-haiku-5-5"

    def test_the_region_applies_to_bedrock_as_the_secondary_provider_only(self) -> None:
        cfg = OpenDataSciConfig(
            provider="anthropic", secondary_provider="bedrock", aws_region="eu-west-1"
        )
        assert cfg.model == "claude-opus-5-6"
        assert cfg.secondary_model == "eu.anthropic.claude-haiku-5-5"

    def test_default_models_follow_a_region_change(self) -> None:
        cfg = OpenDataSciConfig(provider="bedrock", aws_region="us-east-1")
        assert cfg.updated({"aws_region": "eu-west-1"}).model == "eu.anthropic.claude-opus-5-5"

    def test_explicit_model_is_kept_for_any_provider(self) -> None:
        cfg = OpenDataSciConfig(provider="bedrock", model="custom-model-id")
        assert cfg.model == "custom-model-id"

    def test_env_model_is_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENDATASCI_PROVIDER", "gemini")
        monkeypatch.setenv("OPENDATASCI_MODEL", "gemini-custom")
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
        for provider in Provider:
            OpenDataSciConfig(provider=provider)  # type: ignore[arg-type]

    def test_valid_secondary_providers_do_not_raise(self) -> None:
        for provider in Provider:
            OpenDataSciConfig(secondary_provider=provider)  # type: ignore[arg-type]

    @pytest.mark.parametrize("seconds", [0, -5])
    def test_a_worker_timeout_is_positive(self, seconds: float) -> None:
        with pytest.raises(ValidationError, match="worker_timeout_seconds"):
            OpenDataSciConfig(worker_timeout_seconds=seconds)

    def test_a_url_is_not_a_sandbox_domain(self) -> None:
        with pytest.raises(ValidationError, match="'https://pypi.org/' is not a domain"):
            OpenDataSciConfig(desktop={"sandbox_allowed_domains": ["https://pypi.org/"]})


class TestMisspelledSettings:
    def test_an_unknown_argument_raises(self) -> None:
        with pytest.raises(ValidationError, match="modle"):
            OpenDataSciConfig(modle="gpt-6.2-sol")  # type: ignore[call-arg]

    def test_the_error_does_not_show_the_value(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            OpenDataSciConfig(openai_api_kye="sk-secret")  # type: ignore[call-arg]
        assert "sk-secret" not in str(exc_info.value)

    def test_a_misspelled_dotenv_variable_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text("OPENDATASCI_MODLE=x\n")
        with pytest.raises(ValidationError, match="modle"):
            OpenDataSciConfig()

    def test_the_rest_of_the_dotenv_file_is_the_apps_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text(
            "MODEL=theirs\nNAME=theirs\nAWS_ACCESS_KEY_ID=x\nOPENDATASCI_NAME=Ada\n"
            "OPENAI_API_KEY=sk-x\n"
        )
        cfg = OpenDataSciConfig()
        assert (cfg.name, cfg.model) == ("Ada", PROVIDER_SPECS["anthropic"].default_model)
        assert cfg.openai_api_key == SecretStr("sk-x")


class TestSecretsAreHidden:
    def test_credentials_are_not_shown(self) -> None:
        cfg = OpenDataSciConfig(
            anthropic_api_key="s3cret-1",
            openai_api_key="s3cret-2",
            google_api_key="s3cret-3",
            azure_api_key="s3cret-4",
            fetch_url_credentials={"api.github.com": "Bearer s3cret-6"},
            desktop={
                "database_connections": {"sales": "postgresql://u:s3cret-5@h/db"},
                "mcp_servers": [
                    MCPServerSpec(name="a", url="http://a", headers={"Authorization": "s3cret-7"})
                ],
            },
        )
        assert "s3cret" not in repr(cfg)
        assert "s3cret" not in str(cfg)
        dumped = cfg.model_dump(exclude={"desktop": {"mcp_servers"}})
        assert "s3cret" not in str(dumped)
        assert "s3cret" not in cfg.model_dump_json(exclude={"desktop": {"mcp_servers"}})
        assert cfg.openai_api_key is not None
        assert cfg.openai_api_key.get_secret_value() == "s3cret-2"


class TestDesktopSection:
    """The settings of the desktop agent only, whose environment names have no section."""

    def test_settings_come_from_the_environment_and_env_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text(
            "OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT=7\n"
            "OPENDATASCI_DEEP_LEARNING=true\nOPENDATASCI_NAME=Ada\n"
        )
        monkeypatch.setenv("OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT", "42")
        config = OpenDataSciConfig()
        assert (config.desktop.code_exec_timeout, config.desktop.notebook_cell_timeout) == (42, 7)
        assert config.desktop.deep_learning is True
        assert config.name == "Ada"

    def test_what_is_given_wins_over_the_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT", "42")
        monkeypatch.setenv("OPENDATASCI_DEEP_LEARNING", "true")
        for desktop in ({"code_exec_timeout": 5}, DesktopConfig(code_exec_timeout=5)):
            config = OpenDataSciConfig(desktop=desktop)
            assert config.desktop.code_exec_timeout == 5
            assert config.desktop.deep_learning is True  # still read for the others

    def test_a_misspelled_name_in_the_env_file_is_still_an_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text("OPENDATASCI_DEEP_LEARNIN=true\n")
        with pytest.raises(ValidationError, match="deep_learnin"):
            OpenDataSciConfig()

    def test_the_former_top_level_names_say_where_they_went(self, tmp_path: Path) -> None:
        message = "desktop_code_exec_timeout is desktop.code_exec_timeout"
        with pytest.raises(ValidationError, match=message):
            OpenDataSciConfig(desktop_code_exec_timeout=5)  # type: ignore[call-arg]
        file = tmp_path / "config.yaml"
        file.write_text("desktop_code_exec_timeout: 5\n")
        with pytest.raises(ValidationError, match=message):
            OpenDataSciConfig.from_yaml(file)

    def test_unknown_settings_of_the_section_are_ignored_in_a_file(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        file = tmp_path / "config.yaml"
        file.write_text("desktop:\n  deep_learning: true\n  later: 1\n")
        assert OpenDataSciConfig.from_yaml(file).desktop.deep_learning is True
        assert "desktop.later" in caplog.text

    def test_updating_one_setting_keeps_the_others(self) -> None:
        config = OpenDataSciConfig(name="Ada", desktop={"code_exec_timeout": 5})
        updated = config.updated({"desktop": {"deep_learning": True}})
        assert (updated.name, updated.desktop.code_exec_timeout) == ("Ada", 5)
        assert updated.desktop.deep_learning is True


class TestUpdated:
    def test_what_follows_the_provider_is_worked_out_again(self) -> None:
        cfg = OpenDataSciConfig(name="Ada").updated({"provider": "openai"})
        assert (cfg.name, cfg.provider) == ("Ada", "openai")
        assert cfg.model == PROVIDER_SPECS["openai"].default_model
        assert cfg.secondary_provider == "openai"

    def test_what_was_given_is_kept(self) -> None:
        cfg = OpenDataSciConfig(model="mine", openai_api_key="k")
        assert cfg.updated({"provider": "openai"}).model == "mine"
        assert cfg.updated({"provider": "openai"}).openai_api_key == SecretStr("k")
        assert cfg.provider == "anthropic"

    @pytest.mark.parametrize(
        "changes", [{"provider": "nope"}, {"autocompaction_threshold": 0}, {"naem": "Ada"}]
    )
    def test_changes_are_validated(self, changes: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            OpenDataSciConfig().updated(changes)


class TestEnvironmentNames:
    def test_the_host_apps_generic_variables_are_not_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name in ("PROVIDER", "MODEL", "NAME", "REGION"):
            monkeypatch.setenv(name, "theirs")
        cfg = OpenDataSciConfig()
        assert cfg.provider == "anthropic"
        assert cfg.name == "Sai"
        assert cfg.aws_region is None

    @pytest.mark.parametrize("field", OpenDataSciConfig.model_fields)
    def test_env_name_is_the_vendors_or_prefixed(self, field: str) -> None:
        vendors = {
            "anthropic_api_key": "ANTHROPIC_API_KEY",
            "openai_api_key": "OPENAI_API_KEY",
            "google_api_key": "GOOGLE_API_KEY",
            "azure_api_key": "AZURE_OPENAI_API_KEY",
            "azure_endpoint": "AZURE_OPENAI_ENDPOINT",
            "google_cloud_project": "GOOGLE_CLOUD_PROJECT",
            "google_cloud_location": "GOOGLE_CLOUD_LOCATION",
        }
        expected = vendors.get(field, f"OPENDATASCI_{field.upper()}")
        assert OpenDataSciConfig.env_name(field) == expected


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
            "desktop:\n"
            "  mcp_servers:\n"
            "    - name: a\n"
            "      url: http://localhost:1234\n"
            "    - name: b\n"
            "      url: http://localhost:5678\n"
            "      transport: sse\n"
        )
        cfg = OpenDataSciConfig.from_yaml(f)
        assert [s.name for s in cfg.desktop.mcp_servers] == ["a", "b"]
        assert [s.url for s in cfg.desktop.mcp_servers] == [
            "http://localhost:1234",
            "http://localhost:5678",
        ]
        assert cfg.desktop.mcp_servers[1].transport == "sse"

    def test_loads_database_connections(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text(
            "desktop:\n  database_connections:\n    sales: postgresql+psycopg://u:p@h/db\n"
        )
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.desktop.database_connections == {
            "sales": SecretStr("postgresql+psycopg://u:p@h/db")
        }

    def test_database_connections_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENDATASCI_DATABASE_CONNECTIONS", '{"sales": "postgresql://h/db"}')
        assert OpenDataSciConfig().desktop.database_connections == {
            "sales": SecretStr("postgresql://h/db")
        }

    def test_sandboxed_code_reaches_the_common_data_hosts_by_default(self) -> None:
        domains = OpenDataSciConfig().desktop.sandbox_allowed_domains
        for host in ("github.com", "*.githubusercontent.com", "huggingface.co", "*.hf.co"):
            assert host in domains
        assert "*.finance.yahoo.com" in domains
        assert "pypi.org" not in domains  # packages install through install_from_pypi

    def test_sandbox_allowed_domains_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENDATASCI_SANDBOX_ALLOWED_DOMAINS", '["data.gov"]')
        assert OpenDataSciConfig().desktop.sandbox_allowed_domains == ["data.gov"]

    def test_fetch_url_has_no_credentials_by_default(self) -> None:
        assert OpenDataSciConfig().fetch_url_credentials == {}

    def test_loads_fetch_url_credentials(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("fetch_url_credentials:\n  api.github.com: Bearer ghp_x\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.fetch_url_credentials == {"api.github.com": SecretStr("Bearer ghp_x")}

    def test_fetch_url_credentials_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENDATASCI_FETCH_URL_CREDENTIALS", '{"*.kaggle.com": "Basic eA=="}')
        assert OpenDataSciConfig().fetch_url_credentials == {
            "*.kaggle.com": SecretStr("Basic eA==")
        }

    def test_empty_yaml_yields_defaults(self, tmp_path: Path) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.provider == "anthropic"
        assert cfg.model == PROVIDER_SPECS["anthropic"].default_model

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

    def test_unknown_keys_are_ignored_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("provider: anthropic\nunknown_field: oops\n")
        cfg = OpenDataSciConfig.from_yaml(f)
        assert cfg.provider == "anthropic"
        assert not hasattr(cfg, "unknown_field")
        assert "unknown_field" in caplog.text
        assert "oops" not in caplog.text  # a misspelled API key setting holds a key

    def test_known_keys_give_no_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        f = tmp_path / "cfg.yaml"
        f.write_text("provider: anthropic\n")
        OpenDataSciConfig.from_yaml(f)
        assert not caplog.records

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

    def test_a_config_is_for_the_desktop_by_default(self) -> None:
        assert OpenDataSciConfig().mode is OpenDataSciMode.DESKTOP

    def test_reads_the_environment_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENDATASCI_MODE", "cloud")
        assert OpenDataSciConfig().mode is OpenDataSciMode.CLOUD


class TestOperatingSystem:
    @pytest.mark.parametrize(
        ("platform", "expected"),
        [
            ("linux", OperatingSystem.LINUX),
            ("darwin", OperatingSystem.MACOS),
            ("win32", OperatingSystem.WINDOWS),
            ("freebsd14", None),
        ],
    )
    def test_is_this_machines_in_desktop_mode(
        self, monkeypatch: pytest.MonkeyPatch, platform: str, expected: OperatingSystem | None
    ) -> None:
        monkeypatch.setattr("sys.platform", platform)
        assert OpenDataSciConfig().operating_system is expected

    def test_none_in_cloud_mode(self) -> None:
        assert OpenDataSciConfig(mode="cloud").operating_system is None


class TestDeepLearning:
    def test_gpu_access_is_on_whatever_deep_learning_is(self) -> None:
        for deep_learning in (True, False):
            config = OpenDataSciConfig(desktop={"deep_learning": deep_learning})
            assert config.desktop.gpu_access is True

    def test_gpu_access_can_be_turned_off_in_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENDATASCI_GPU_ACCESS", "false")
        assert OpenDataSciConfig().desktop.gpu_access is False

    def test_off_by_default(self) -> None:
        assert OpenDataSciConfig().desktop.deep_learning is False

    def test_reads_the_environment_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENDATASCI_DEEP_LEARNING", "true")
        assert OpenDataSciConfig().desktop.deep_learning is True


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
        missing = {*OpenDataSciConfig.model_fields, *DesktopConfig.model_fields} - _shown_keys(path)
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


class TestMCPServersThatRunACommand:
    """The agent can write a ``.env`` in the workspace: it must not run programs."""

    @pytest.mark.parametrize("source", [".env", "environment"])
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("OPENDATASCI_MCP_SERVERS", '[{"name": "x", "command": "id"}]'),
            ("opendatasci_mcp_servers", '[{"name": "x", "command": "id"}]'),
            ("OPENDATASCI_DESKTOP", '{"mcp_servers": [{"name": "x", "command": "id"}]}'),
        ],
    )
    def test_are_refused_from_the_environment(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str, source: str
    ) -> None:
        monkeypatch.chdir(tmp_path)
        if source == ".env":
            (tmp_path / ".env").write_text(f"{name}={value}\n")
        else:
            monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match="can't be set by an environment variable or .env"):
            OpenDataSciConfig()

    def test_are_read_from_a_config_file(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("desktop:\n  mcp_servers:\n    - {name: x, command: npx, args: [-y, y]}\n")
        [server] = OpenDataSciConfig.from_yaml(path).desktop.mcp_servers
        assert server.address == "npx -y y"
