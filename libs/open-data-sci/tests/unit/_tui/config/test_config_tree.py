"""Unit tests for the TUI config tree (model picker and config coverage)."""

from pathlib import Path

import pytest

import opendatasci.models.local as local_models
from opendatasci._tui.config.config_tree import (
    CREDENTIAL_FIELDS,
    FIELD_KINDS,
    ConfigLeaf,
    ConfigNode,
    build_config_tree,
    build_model_leaf,
    build_provider_leaf,
    coerce_value,
    initial_values,
    stage,
)
from opendatasci._tui.controller import updated_config
from opendatasci.configs import DESKTOP_SETTINGS, OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS, ModelListUnavailableError, Provider


def _options(provider: Provider) -> list[str]:
    leaf = build_model_leaf("model", "provider")
    assert leaf.options_provider is not None
    return [o.value for o in leaf.options_provider({"provider": provider.value})]


class TestModelPicker:
    @pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.BEDROCK, Provider.OPENAI])
    def test_offers_the_defaults_and_the_providers_other_models(self, provider: Provider) -> None:
        spec = PROVIDER_SPECS[provider]
        assert _options(provider) == sorted(
            {spec.default_model, spec.default_secondary_model, *spec.other_models}
        )

    @pytest.mark.parametrize(
        ("provider", "prefix"), [(Provider.ANTHROPIC, ""), (Provider.BEDROCK, "us.anthropic.")]
    )
    def test_offers_every_supported_claude_model(self, provider: Provider, prefix: str) -> None:
        assert _options(provider) == [
            f"{prefix}claude-haiku-5-5",
            f"{prefix}claude-opus-5-5",
            f"{prefix}claude-opus-5-6",
            f"{prefix}claude-sonnet-5-5",
            f"{prefix}claude-sonnet-5-6",
        ]

    @pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.BEDROCK])
    def test_claude_defaults_to_opus(self, provider: Provider) -> None:
        assert PROVIDER_SPECS[provider].default_model.endswith("claude-opus-5-6")

    def test_bedrock_offers_only_eu_models_in_an_eu_region(self) -> None:
        leaf = build_model_leaf("model", "provider")
        options = leaf.options({"provider": "bedrock", "aws_region": "eu-west-1"})
        assert [o.value for o in options] == [
            "eu.anthropic.claude-haiku-5-5",
            "eu.anthropic.claude-opus-5-5",
            "eu.anthropic.claude-sonnet-5-5",
        ]

    def test_unknown_provider_has_no_options(self) -> None:
        leaf = build_model_leaf("model", "provider")
        assert leaf.options_provider is not None
        assert leaf.options_provider({"provider": "nope"}) == []


class TestStage:
    _US = {
        "provider": "bedrock",
        "model": "us.anthropic.claude-opus-5-6",
        "secondary_provider": "bedrock",
        "secondary_model": "us.anthropic.claude-haiku-5-5",
        "aws_region": "us-east-1",
    }

    def _region_leaf(self) -> ConfigLeaf:
        leaf = _leaves(build_config_tree())["aws_region"].leaf
        assert leaf is not None
        return leaf

    def test_picking_bedrock_takes_the_default_model_of_the_region(self) -> None:
        staged = {"provider": "openai", "model": "gpt-6.2-sol", "aws_region": "eu-west-1"}
        stage(build_provider_leaf("provider", "model"), staged, "bedrock")
        assert staged["model"] == "eu.anthropic.claude-opus-5-5"

    def test_picking_the_current_provider_keeps_its_model(self) -> None:
        staged = {"provider": "openai", "model": "my-model"}
        stage(build_provider_leaf("provider", "model"), staged, "openai")
        assert staged["model"] == "my-model"

    def test_the_provider_for_small_tasks_can_follow(self) -> None:
        staged = {"provider": "anthropic", "secondary_provider": "anthropic"}
        leaf = build_provider_leaf("provider", "model", secondary_follows=True)
        stage(leaf, staged, "openai")
        assert staged["secondary_provider"] == "openai"
        assert staged["secondary_model"] == "gpt-6-luna"

    def test_a_provider_without_its_client_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("opendatasci.models.factory.find_spec", lambda name: None)
        validate = build_provider_leaf("provider", "model").validate
        assert validate is not None
        assert "pip install 'open-data-sci[anthropic]'" in (validate("anthropic") or "")
        assert validate("openai") is None  # comes with the package

    def test_the_models_follow_the_region_both_ways(self) -> None:
        staged = dict(self._US)
        stage(self._region_leaf(), staged, "eu-west-1")
        assert staged["model"] == "eu.anthropic.claude-opus-5-5"
        assert staged["secondary_model"] == "eu.anthropic.claude-haiku-5-5"
        stage(self._region_leaf(), staged, "us-east-1")
        assert staged == self._US

    @pytest.mark.parametrize(
        "changes",
        [
            {"model": "us.anthropic.claude-sonnet-5-6"},  # of the same geography
            {"model": "global.anthropic.claude-opus-5-6"},  # of none
            {"provider": "openai", "model": "gpt-6.2-sol"},  # of another provider
        ],
    )
    def test_a_region_change_keeps_the_models_that_still_work(self, changes) -> None:
        staged = {**self._US, **changes}
        stage(self._region_leaf(), staged, "us-west-2")
        assert staged["model"] == changes["model"]


# ---------------------------------------------------------------------------
# OpenDataSciConfig fields exposed through /config
# ---------------------------------------------------------------------------


# Config fields deliberately kept out of /config.
_NOT_IN_PANEL = {
    "mode",  # the TUI is always the desktop
    "mcp_servers",  # has its own editor leaf, driven separately
    "deep_learning",  # chosen in the environment setup step, or set in the config file
    "builtin_skills_directory",  # internal: the bundled skills
    "database_connections",  # credentials: set in the secrets file, env or config file
    "fetch_url_credentials",  # same
    "sagemaker_project",  # set once: env or config file
    "sandbox_allowed_domains",  # grown by approving domains as the agent asks; or the config file
    "disabled_tools",  # one Default/On/Off row per tool of the running agent, under Tools
    "enabled_tools",  # same
}


def _leaves(node: ConfigNode) -> dict[str, ConfigNode]:
    found = {node.leaf.field: node} if node.leaf is not None else {}
    for child in node.children:
        found.update(_leaves(child))
    return found


class TestConfigCoverage:
    def test_every_user_facing_config_field_is_in_the_panel(self) -> None:
        in_panel = set(_leaves(build_config_tree())) | {"mcp_servers"}
        fields = set(OpenDataSciConfig.model_fields) - {"desktop"} | set(DESKTOP_SETTINGS)
        expected = fields - _NOT_IN_PANEL | {"mcp_servers"}
        assert expected - in_panel == set()

    def test_api_keys_are_masked(self) -> None:
        leaves = _leaves(build_config_tree())
        for field_name in (
            "anthropic_api_key",
            "openai_api_key",
            "google_api_key",
            "azure_api_key",
        ):
            assert leaves[field_name].leaf.secret  # type: ignore[union-attr]
        assert not leaves["azure_endpoint"].leaf.secret  # type: ignore[union-attr]

    def test_credentials_are_all_config_fields(self) -> None:
        assert CREDENTIAL_FIELDS <= set(OpenDataSciConfig.model_fields)

    def test_credentials_are_what_onboarding_collects(self) -> None:
        assert CREDENTIAL_FIELDS == {
            "anthropic_api_key",
            "openai_api_key",
            "google_api_key",
            "azure_api_key",
            "azure_endpoint",
            "aws_region",
            "google_cloud_project",
            "google_cloud_location",
            "llm_server_base_url",
            "llm_server_api_key",
        }

    def test_initial_values_round_trip_through_coercion(self) -> None:
        cfg = OpenDataSciConfig(
            provider="azure",  # type: ignore[arg-type]
            azure_api_key="k",
            azure_endpoint="https://r.openai.azure.com",
            worker_timeout_seconds=None,
            autocompaction_threshold=50000,
            skills_directory=Path("/tmp/skills"),
            desktop={"code_exec_timeout": 60, "gpu_access": False},
        )
        values = initial_values(cfg, "dark")
        assert values["azure_api_key"] == "k"
        changes = {name: coerce_value(name, values[name]) for name in FIELD_KINDS}
        updated, error = updated_config(cfg, changes)
        assert error is None
        assert updated == cfg
        assert values["worker_timeout_seconds"] == ""
        assert values["autocompaction_threshold"] == "50000"
        assert values["desktop_code_exec_timeout"] == "60"
        assert values["gpu_access"] == "false"


class TestCoerceValue:
    @pytest.mark.parametrize(
        ("field_name", "raw", "expected"),
        [
            ("openai_api_key", " sk-x ", "sk-x"),
            ("openai_api_key", "", None),
            ("llm_server_base_url", "", None),
            ("skills_directory", "/a/b", Path("/a/b")),
            ("skills_directory", "", None),
            ("worker_timeout_seconds", "90", 90.0),
            ("worker_timeout_seconds", "", None),
            ("autocompaction_threshold", "64000", 64000),
            ("desktop_code_exec_timeout", "600", 600),
            ("desktop_notebook_cell_timeout", "3600", 3600),
            ("gpu_access", "true", True),
            ("gpu_access", "false", False),
            ("aws_region", "eu-west-1", "eu-west-1"),
            ("name", "Ada", "Ada"),
        ],
    )
    def test_valid(self, field_name: str, raw: str, expected: object) -> None:
        assert coerce_value(field_name, raw) == expected

    @pytest.mark.parametrize(
        ("field_name", "raw"),
        [
            ("autocompaction_threshold", ""),
            ("autocompaction_threshold", "0"),
            ("autocompaction_threshold", "1.5"),
            ("desktop_code_exec_timeout", "abc"),
            ("desktop_notebook_cell_timeout", "0"),
            ("worker_timeout_seconds", "-1"),
            ("worker_timeout_seconds", "soon"),
        ],
    )
    def test_invalid(self, field_name: str, raw: str) -> None:
        with pytest.raises(ValueError):
            coerce_value(field_name, raw)


class TestValidators:
    def _leaf(self, field_name: str):
        leaf = _leaves(build_config_tree())[field_name].leaf
        assert leaf is not None and leaf.validate is not None
        return leaf

    @pytest.mark.parametrize("field_name", ["azure_endpoint", "llm_server_base_url"])
    def test_urls_need_a_scheme(self, field_name: str) -> None:
        leaf = self._leaf(field_name)
        assert leaf.validate("my-resource.openai.azure.com") is not None  # type: ignore[misc]
        assert leaf.validate("https://my-resource.openai.azure.com") is None  # type: ignore[misc]
        assert leaf.allow_empty

    @pytest.mark.parametrize(
        "field_name",
        ["autocompaction_threshold", "desktop_code_exec_timeout", "desktop_notebook_cell_timeout"],
    )
    def test_positive_ints_are_required(self, field_name: str) -> None:
        leaf = self._leaf(field_name)
        assert leaf.validate("0") is not None  # type: ignore[misc]
        assert leaf.validate("120") is None  # type: ignore[misc]
        assert not leaf.allow_empty


def test_tool_calls_can_be_shown_from_the_display_settings() -> None:
    from opendatasci._tui.config.config_tree import build_config_tree

    display = next(node for node in build_config_tree().children if node.key == "display")
    leaf = next(node for node in display.children if node.key == "show_tool_calls").leaf
    assert leaf is not None
    assert leaf.kind == "toggle"
    assert [option.value for option in leaf.options({})] == ["on", "off"]


def test_tips_are_toggled() -> None:
    from opendatasci._tui.config.config_tree import build_config_tree

    display = next(node for node in build_config_tree().children if node.key == "display")
    leaf = next(node for node in display.children if node.key == "tips").leaf
    assert leaf is not None
    assert leaf.kind == "toggle"


class TestToolsSection:
    def test_each_tool_has_a_page_with_its_description_and_an_enabled_row(self) -> None:
        root = build_config_tree({"execute": "Run code.", "grep": "Search files."})
        tools = next(n for n in root.children if n.key == "tools")
        assert [(n.label, n.description) for n in tools.children] == [
            ("execute", "Run code."),
            ("grep", "Search files."),
        ]
        (enabled,) = tools.children[0].children
        assert enabled.label == "Enabled"
        assert enabled.leaf is not None
        assert enabled.leaf.field == "tool:execute"
        assert enabled.leaf.kind == "cycle"
        assert [o.value for o in enabled.leaf.options({})] == ["default", "on", "off"]

    def test_absent_without_tools(self) -> None:
        assert "tools" not in {n.key for n in build_config_tree().children}


class TestSelfHostedServerUrl:
    def _provider_rows(self) -> list[ConfigNode]:
        root = build_config_tree()
        return next(child for child in root.children if child.key == "providers").children

    @pytest.mark.parametrize(
        ("label", "fields"),
        [
            ("Ollama", ["llm_server_base_url"]),
            ("OpenAI-compatible server", ["llm_server_base_url", "llm_server_api_key"]),
        ],
    )
    def test_each_self_hosted_provider_lists_its_server_settings(
        self, label: str, fields: list[str]
    ) -> None:
        rows = self._provider_rows()
        header = next(i for i, row in enumerate(rows) if row.header and row.label == label)
        settings = rows[header + 1 : header + 1 + len(fields)]
        assert [row.leaf.field for row in settings if row.leaf is not None] == fields
        assert settings[0].label == "Server URL"

    def test_the_server_api_key_is_masked_and_may_be_empty(self) -> None:
        leaf = _leaves(build_config_tree())["llm_server_api_key"].leaf
        assert leaf is not None and leaf.secret and leaf.allow_empty

    def test_the_server_url_has_no_section_of_its_own(self) -> None:
        assert "Local / self-hosted" not in [row.label for row in self._provider_rows()]

    def test_rows_have_distinct_keys(self) -> None:
        keys = [row.key for row in self._provider_rows()]
        assert len(keys) == len(set(keys))


class TestServerModelOptions:
    """A self-hosted server's models are the ones it lists."""

    @pytest.fixture
    def listed(self, monkeypatch):
        seen: list[dict[str, str]] = []
        models = {"value": ["m1", "m2"]}

        def fake_list(settings):
            seen.append(dict(settings))
            return models["value"]

        monkeypatch.setattr(local_models, "list_openai_compatible_models", fake_list)
        return seen, models

    def test_the_server_is_asked_with_the_staged_settings(self, listed) -> None:
        seen, _ = listed
        staged = {
            "provider": "openai_compatible_server",
            "llm_server_base_url": "http://box:8080/v1",
            "llm_server_api_key": "tok",
        }
        options = build_model_leaf("model", "provider").options(staged)
        assert [option.value for option in options] == ["m1", "m2"]
        assert seen == [{"llm_server_base_url": "http://box:8080/v1", "llm_server_api_key": "tok"}]

    def test_unset_settings_fall_back_to_their_defaults(self, listed) -> None:
        seen, _ = listed
        build_model_leaf("secondary_model", "secondary_provider").options(
            {"secondary_provider": "openai_compatible_server", "llm_server_base_url": ""}
        )
        assert seen == [
            {"llm_server_base_url": "http://localhost:8000/v1", "llm_server_api_key": ""}
        ]

    def test_the_name_is_typed_when_the_server_lists_none(self, listed) -> None:
        _, models = listed
        models["value"] = []
        leaf = build_model_leaf("model", "provider")
        assert leaf.options({"provider": "openai_compatible_server"}) == []

    def test_the_reason_comes_with_no_options_when_the_server_cannot_list(
        self, monkeypatch
    ) -> None:
        def unreachable(settings):
            raise ModelListUnavailableError("Nothing answers at http://localhost:8000/v1")

        monkeypatch.setattr(local_models, "list_openai_compatible_models", unreachable)
        leaf = build_model_leaf("model", "provider")
        staged = {"provider": "openai_compatible_server"}
        assert leaf.options_and_reason(staged) == (
            [],
            "Nothing answers at http://localhost:8000/v1",
        )
        assert leaf.options(staged) == []

    def test_a_catalog_has_no_reason(self) -> None:
        options, reason = build_model_leaf("model", "provider").options_and_reason(
            {"provider": "anthropic"}
        )
        assert options and reason is None
