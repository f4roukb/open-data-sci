"""Data model for the selection-driven config panels (/config, /settings, /models).

Pure logic, no Textual — the menu tree and its option lists are plain data so
``config_screen.py`` (rendering) and ``startup_wizard_screen.py`` (the linear
startup flow) can both walk the same structures, and so this module stays
unit-testable without a running app.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Literal, Mapping

from opendatasci._tui import tips as _tips
from opendatasci._tui.chat.commands import _PROVIDER_DISPLAY
from opendatasci._tui.config.onboarding import PROVIDER_REQUIRED_FIELDS
from opendatasci._tui.style import theme as _theme
from opendatasci.configs import (
    DEFAULT_MODEL,
    DEFAULT_SECONDARY_MODEL,
    OpenDataSciConfig,
)
from opendatasci.models.providers import Provider

# Providers with no fixed model catalog — the model is whatever the user's
# self-hosted endpoint exposes, so picking one always falls back to free text.
# Staged-value key of a tool's Enabled row: TOOL_FIELD_PREFIX + tool name.
TOOL_FIELD_PREFIX = "tool:"

_NO_CATALOG_PROVIDERS = frozenset({Provider.OLLAMA, Provider.OPENAI_COMPATIBLE_SERVER})

# The four OpenDataSciConfig fields a startup/config selection can touch.
SELECTION_FIELDS: tuple[str, ...] = ("provider", "model", "secondary_provider", "secondary_model")

# How a staged string converts back into its OpenDataSciConfig value.  Fields
# not listed here (provider / model selections, name) are plain strings.
#   optional_str   "" -> None
#   optional_path  "" -> None, otherwise Path
#   optional_float "" -> None, otherwise float
#   positive_int   int > 0
FieldKind = Literal["optional_str", "optional_path", "optional_float", "positive_int"]
FIELD_KINDS: dict[str, FieldKind] = {
    "anthropic_api_key": "optional_str",
    "openai_api_key": "optional_str",
    "google_api_key": "optional_str",
    "azure_api_key": "optional_str",
    "azure_endpoint": "optional_str",
    "google_cloud_project": "optional_str",
    "google_cloud_location": "optional_str",
    "llm_server_base_url": "optional_str",
    "skills_directory": "optional_path",
    "worker_timeout_seconds": "optional_float",
    "autocompaction_threshold": "positive_int",
    "desktop_code_exec_timeout": "positive_int",
    "desktop_notebook_cell_timeout": "positive_int",
}

# Provider credentials and endpoints: what onboarding collects, plus the
# self-hosted server URL.  /config persists these to the secrets store, not to
# the plain settings file.
CREDENTIAL_FIELDS: frozenset[str] = frozenset(
    {f.field for fields in PROVIDER_REQUIRED_FIELDS.values() for f in fields}
) | {"llm_server_base_url"}


def coerce_value(field_name: str, raw: str) -> object:
    """Convert one staged string to its config value; raises ``ValueError``."""
    kind = FIELD_KINDS.get(field_name)
    return raw.strip() if kind is None else _coerce(kind, raw)


def _coerce(kind: FieldKind, raw: str) -> object:
    value = raw.strip()
    if not value:
        if kind == "positive_int":
            raise ValueError("a value is required")
        return None
    if kind == "optional_str":
        return value
    if kind == "optional_path":
        return Path(value).expanduser()
    if kind == "optional_float":
        number = float(value)
        if number <= 0:
            raise ValueError("must be greater than 0")
        return number
    integer = int(value)
    if integer <= 0:
        raise ValueError("must be greater than 0")
    return integer


@dataclass(frozen=True)
class ConfigOption:
    value: str
    label: str
    description: str = ""


@dataclass(frozen=True)
class ConfigLeaf:
    field: str
    static_options: list[ConfigOption] | None = None
    options_provider: Callable[[dict[str, str]], list[ConfigOption]] | None = None
    text_placeholder: str = ""
    # When this leaf's staged value changes, also reset staged[linked_field]
    # to linked_default(new_value) — used so picking a new provider resets
    # its paired model to that provider's default.
    linked_field: str | None = None
    linked_default: Callable[[str], str] | None = None
    # How ConfigScreen edits the value:
    #   choice       pick from a list of the options, or type it in its row
    #                when there are none
    #   toggle       Enter flips between the two options, in the row
    #   cycle        Enter starts, Left/Right step through the options, Enter
    #                sets, Escape restores, all in the row
    #   mcp_servers  a dedicated add/remove flow
    kind: Literal["choice", "toggle", "cycle", "mcp_servers"] = "choice"
    # Whether submitting an empty text value stages "" (meaning "unset / use
    # the default") rather than being treated as a no-op. Only leaves with an
    # explicit null-equals-default meaning set this.
    allow_empty: bool = False
    # Optional validator run against a text leaf's submitted value before
    # staging. Returns an error message to reject the value (the input stays
    # open for another attempt), or None to accept it. Never called for an
    # empty submission when allow_empty is True.
    validate: Callable[[str], str | None] | None = None
    # Mask the value: password-style input, and "set" instead of the value in
    # the menu row.  Used for API keys.
    secret: bool = False

    def options(self, staged: dict[str, str]) -> list[ConfigOption]:
        """Selectable options for the current *staged* values.

        An empty result means "no catalog" — the caller should fall back to
        a free-text input instead of a list.
        """
        if self.static_options is not None:
            return self.static_options
        if self.options_provider is not None:
            return self.options_provider(staged)
        return []


@dataclass(frozen=True)
class ConfigNode:
    key: str
    label: str
    children: list["ConfigNode"] = field(default_factory=list)
    leaf: ConfigLeaf | None = None
    # A non-selectable section label rendered inline among its siblings (e.g.
    # "Primary Model" grouping the Model/Temperature rows that follow it) —
    # has no children and no leaf of its own.
    header: bool = False
    # Shown above the node's rows when it is opened.
    description: str = ""


def _provider_options(_staged: dict[str, str]) -> list[ConfigOption]:
    options = [ConfigOption(p.value, _PROVIDER_DISPLAY.get(p, p.value.title())) for p in Provider]
    return sorted(options, key=lambda o: o.label.lower())


def _model_options_for(provider_field: str) -> Callable[[dict[str, str]], list[ConfigOption]]:
    def resolve(staged: dict[str, str]) -> list[ConfigOption]:
        try:
            provider = Provider(staged.get(provider_field, ""))
        except ValueError:
            return []
        if provider in _NO_CATALOG_PROVIDERS:
            return []
        candidates = {DEFAULT_MODEL.get(provider), DEFAULT_SECONDARY_MODEL.get(provider)}
        return [ConfigOption(m, m) for m in sorted(c for c in candidates if c)]

    return resolve


def _default_model_for(provider_value: str) -> str:
    try:
        provider = Provider(provider_value)
    except ValueError:
        return ""
    return DEFAULT_MODEL.get(provider, "")


def _default_secondary_model_for(provider_value: str) -> str:
    try:
        provider = Provider(provider_value)
    except ValueError:
        return ""
    return DEFAULT_SECONDARY_MODEL.get(provider, "")


def build_theme_leaf() -> ConfigLeaf:
    """The colour-theme picker, one option per built-in theme."""
    return ConfigLeaf(
        field="theme",
        static_options=[
            ConfigOption(name, name, desc) for name, desc in _theme.THEME_DESCRIPTIONS.items()
        ],
    )


def build_tool_calls_leaf() -> ConfigLeaf:
    return ConfigLeaf(
        field="show_tool_calls",
        kind="toggle",
        static_options=[
            ConfigOption("on", "On", "Show each tool the agent runs"),
            ConfigOption("off", "Off", "Show only what the agent says it is doing"),
        ],
    )


def build_tips_leaf() -> ConfigLeaf:
    return ConfigLeaf(
        field="tips",
        kind="toggle",
        static_options=[
            ConfigOption("on", "On", "Show rotating tips in the footer"),
            ConfigOption("off", "Off", "Hide the footer tips"),
        ],
    )


def build_provider_leaf(field_name: str, linked_field: str) -> ConfigLeaf:
    """A provider picker for *field_name*; picking one resets *linked_field*
    (its model) to that provider's default."""
    linked_default = _default_model_for if linked_field == "model" else _default_secondary_model_for
    return ConfigLeaf(
        field=field_name,
        options_provider=_provider_options,
        linked_field=linked_field,
        linked_default=linked_default,
    )


def build_model_leaf(field_name: str, provider_field: str) -> ConfigLeaf:
    """A model picker for *field_name*, offering the catalog of the provider
    staged in *provider_field* (free text when it has none)."""
    return ConfigLeaf(
        field=field_name,
        options_provider=_model_options_for(provider_field),
        text_placeholder="Model name",
    )


def _validate_positive_int(value: str) -> str | None:
    try:
        _coerce("positive_int", value)
    except ValueError:
        return f"Enter a whole number greater than 0: {value!r}"
    return None


def _validate_positive_number(value: str) -> str | None:
    try:
        _coerce("optional_float", value)
    except ValueError:
        return f"Enter a number greater than 0: {value!r}"
    return None


def _validate_url(value: str) -> str | None:
    if not value.startswith(("http://", "https://")):
        return f"Enter a URL starting with http:// or https://: {value!r}"
    return None


def build_api_key_leaf(field_name: str) -> ConfigLeaf:
    return ConfigLeaf(field=field_name, text_placeholder="API key", allow_empty=True, secret=True)


def build_text_leaf(
    field_name: str,
    placeholder: str,
    *,
    allow_empty: bool = True,
    validate: Callable[[str], str | None] | None = None,
) -> ConfigLeaf:
    return ConfigLeaf(
        field=field_name,
        text_placeholder=placeholder,
        allow_empty=allow_empty,
        validate=validate,
    )


def build_mcp_servers_leaf() -> ConfigLeaf:
    return ConfigLeaf(field="mcp_servers", kind="mcp_servers")


def build_skills_leaf() -> ConfigLeaf:
    return build_text_leaf("skills_directory", "Path to skills folder (empty: none)")


def build_agent_name_leaf() -> ConfigLeaf:
    return ConfigLeaf(field="name", text_placeholder="Agent name")


def build_worker_timeout_leaf() -> ConfigLeaf:
    return build_text_leaf(
        "worker_timeout_seconds", "Seconds (empty: no limit)", validate=_validate_positive_number
    )


def _provider_header(key: str, provider: Provider) -> ConfigNode:
    return ConfigNode(key=key, label=_PROVIDER_DISPLAY.get(provider, provider.value), header=True)


def _format_number(value: float) -> str:
    """Render a float without a trailing ``.0`` for whole numbers."""
    return str(int(value)) if value == int(value) else str(value)


def build_tool_leaf(name: str) -> ConfigLeaf:
    return ConfigLeaf(
        field=f"{TOOL_FIELD_PREFIX}{name}",
        kind="cycle",
        static_options=[
            ConfigOption("default", "Default", "As the release ships it"),
            ConfigOption("on", "On", "Given to the agent when it can work"),
            ConfigOption("off", "Off", "Never given to the agent"),
        ],
    )


def _tool_page(name: str, description: str) -> ConfigNode:
    enabled = ConfigNode(key="enabled", label="Enabled", leaf=build_tool_leaf(name))
    return ConfigNode(key=name, label=name, description=description, children=[enabled])


def build_config_tree(tools: Mapping[str, str] | None = None) -> ConfigNode:
    """The full /config (alias /settings) menu. Sections, and entries within
    each section, are kept in lexical (alphabetical) order, except within
    "Models": provider precedes model there since the model catalog offered
    depends on whichever provider is currently staged.  "Providers" groups
    each provider's credentials under a header, in the same order as the
    provider picker.  "Tools" has a page for each of *tools*, the running
    agent's built-in tools by name with their descriptions, in its order, and
    is left out when there are none."""
    tools_node = ConfigNode(
        key="tools",
        label="Tools",
        children=[_tool_page(name, description) for name, description in (tools or {}).items()],
    )
    return ConfigNode(
        key="root",
        label="Configure",
        children=[
            ConfigNode(
                key="context",
                label="Context",
                children=[
                    ConfigNode(
                        key="autocompaction_threshold",
                        label="Autocompaction threshold",
                        leaf=build_text_leaf(
                            "autocompaction_threshold",
                            "Tokens",
                            allow_empty=False,
                            validate=_validate_positive_int,
                        ),
                    ),
                ],
            ),
            ConfigNode(
                key="display",
                label="Display",
                children=[
                    ConfigNode(key="theme", label="Theme", leaf=build_theme_leaf()),
                    ConfigNode(key="tips", label="Tips", leaf=build_tips_leaf()),
                    ConfigNode(
                        key="show_tool_calls", label="Tool calls", leaf=build_tool_calls_leaf()
                    ),
                ],
            ),
            ConfigNode(
                key="integrations",
                label="Integrations",
                children=[
                    ConfigNode(
                        key="skills_directory",
                        label="Custom skills",
                        leaf=build_skills_leaf(),
                    ),
                    ConfigNode(
                        key="mcp_servers", label="MCP Servers", leaf=build_mcp_servers_leaf()
                    ),
                ],
            ),
            ConfigNode(
                key="models",
                label="Models",
                children=[
                    ConfigNode(key="primary_model_header", label="Primary Model", header=True),
                    ConfigNode(
                        key="primary_provider",
                        label="Provider",
                        leaf=build_provider_leaf("provider", "model"),
                    ),
                    ConfigNode(
                        key="primary_model",
                        label="Model",
                        leaf=build_model_leaf("model", "provider"),
                    ),
                    ConfigNode(key="secondary_model_header", label="Secondary Model", header=True),
                    ConfigNode(
                        key="secondary_provider",
                        label="Provider",
                        leaf=build_provider_leaf("secondary_provider", "secondary_model"),
                    ),
                    ConfigNode(
                        key="secondary_model",
                        label="Model",
                        leaf=build_model_leaf("secondary_model", "secondary_provider"),
                    ),
                ],
            ),
            ConfigNode(
                key="personalization",
                label="Personalization",
                children=[
                    ConfigNode(key="agent_name", label="Agent name", leaf=build_agent_name_leaf()),
                ],
            ),
            ConfigNode(
                key="providers",
                label="Providers",
                children=[
                    _provider_header("anthropic_header", Provider.ANTHROPIC),
                    ConfigNode(
                        key="anthropic_api_key",
                        label="API key",
                        leaf=build_api_key_leaf("anthropic_api_key"),
                    ),
                    _provider_header("bedrock_header", Provider.BEDROCK),
                    ConfigNode(
                        key="aws_region",
                        label="Region",
                        leaf=build_text_leaf("aws_region", "e.g. us-east-1", allow_empty=False),
                    ),
                    _provider_header("azure_header", Provider.AZURE),
                    ConfigNode(
                        key="azure_api_key",
                        label="API key",
                        leaf=build_api_key_leaf("azure_api_key"),
                    ),
                    ConfigNode(
                        key="azure_endpoint",
                        label="Endpoint",
                        leaf=build_text_leaf(
                            "azure_endpoint",
                            "https://my-resource.openai.azure.com",
                            validate=_validate_url,
                        ),
                    ),
                    _provider_header("gemini_header", Provider.GEMINI),
                    ConfigNode(
                        key="google_api_key",
                        label="API key",
                        leaf=build_api_key_leaf("google_api_key"),
                    ),
                    _provider_header("vertexai_header", Provider.VERTEXAI),
                    ConfigNode(
                        key="google_cloud_project",
                        label="Project",
                        leaf=build_text_leaf("google_cloud_project", "GCP project ID"),
                    ),
                    ConfigNode(
                        key="google_cloud_location",
                        label="Location",
                        leaf=build_text_leaf("google_cloud_location", "e.g. us-central1"),
                    ),
                    ConfigNode(key="local_header", label="Local / self-hosted", header=True),
                    ConfigNode(
                        key="llm_server_base_url",
                        label="Server URL",
                        leaf=build_text_leaf(
                            "llm_server_base_url",
                            "Empty: provider default (localhost)",
                            validate=_validate_url,
                        ),
                    ),
                    _provider_header("openai_header", Provider.OPENAI),
                    ConfigNode(
                        key="openai_api_key",
                        label="API key",
                        leaf=build_api_key_leaf("openai_api_key"),
                    ),
                ],
            ),
            ConfigNode(
                key="sandbox",
                label="Sandbox",
                children=[
                    ConfigNode(
                        key="desktop_code_exec_timeout",
                        label="Code execution timeout",
                        leaf=build_text_leaf(
                            "desktop_code_exec_timeout",
                            "Seconds",
                            allow_empty=False,
                            validate=_validate_positive_int,
                        ),
                    ),
                    ConfigNode(
                        key="desktop_notebook_cell_timeout",
                        label="Notebook cell timeout",
                        leaf=build_text_leaf(
                            "desktop_notebook_cell_timeout",
                            "Seconds",
                            allow_empty=False,
                            validate=_validate_positive_int,
                        ),
                    ),
                ],
            ),
            ConfigNode(
                key="subagents",
                label="Subagents",
                children=[
                    ConfigNode(
                        key="worker_timeout",
                        label="Worker timeout",
                        leaf=build_worker_timeout_leaf(),
                    ),
                ],
            ),
            *([tools_node] if tools_node.children else []),
        ],
    )


def _as_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return _format_number(value)
    return str(value)


def initial_values(cfg: OpenDataSciConfig, theme_name: str) -> dict[str, str]:
    """Seed the staged-values dict from the current config and active theme."""
    values = {
        "theme": theme_name,
        "tips": "on" if _tips.enabled else "off",
        "provider": str(cfg.provider),
        "model": cfg.model,
        "secondary_provider": str(cfg.secondary_provider),
        "secondary_model": cfg.secondary_model,
        "name": cfg.name,
        "aws_region": cfg.aws_region,
    }
    for field_name in FIELD_KINDS:
        values[field_name] = _as_text(getattr(cfg, field_name))
    return values


def diff_values(initial: dict[str, str], staged: dict[str, str]) -> dict[str, str]:
    """Only the keys whose value actually changed."""
    return {k: v for k, v in staged.items() if initial.get(k) != v}
