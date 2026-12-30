"""Data model for the selection-driven config panels (/config, /settings, /models).

Pure logic, no Textual — the menu tree and its option lists are plain data so
``config_screen.py`` (rendering) and ``startup_wizard_screen.py`` (the linear
startup flow) can both walk the same structures, and so this module stays
unit-testable without a running app.
"""

from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Callable, Literal, Mapping

from pydantic import SecretStr

from opendatasci._tui import tips as _tips
from opendatasci._tui.style import theme as _theme
from opendatasci.configs import DESKTOP_SETTINGS, OpenDataSciConfig
from opendatasci.entities.providers import (
    PROVIDER_SPECS,
    ModelListUnavailableError,
    Provider,
    ProviderSpec,
    RequiredField,
    regional_spec,
)
from opendatasci.models.factory import missing_client_message

# Staged-value key of a tool's Enabled row: TOOL_FIELD_PREFIX + tool name.
TOOL_FIELD_PREFIX = "tool:"


# The four OpenDataSciConfig fields a startup/config selection can touch.
SELECTION_FIELDS: tuple[str, ...] = ("provider", "model", "secondary_provider", "secondary_model")

# What the providers need, as listed in their specs.
PROVIDER_FIELDS: tuple[RequiredField, ...] = tuple(
    field for spec in PROVIDER_SPECS.values() for field in spec.required_fields
)

# How a staged string converts back into its OpenDataSciConfig value.  Fields
# not listed here (provider / model selections, name) are plain strings.  Desktop
# settings go by their flat name (see ``DESKTOP_SETTINGS``).
#   optional_str   "" -> None
#   optional_path  "" -> None, otherwise Path
#   optional_float "" -> None, otherwise float
#   positive_int   int > 0
#   bool           "true" / "false"
FieldKind = Literal["optional_str", "optional_path", "optional_float", "positive_int", "bool"]
FIELD_KINDS: dict[str, FieldKind] = {
    **{
        field.field: "optional_str"
        for field in PROVIDER_FIELDS
        if OpenDataSciConfig.model_fields[field.field].default is None
    },
    "skills_directory": "optional_path",
    "worker_timeout_seconds": "optional_float",
    "autocompaction_threshold": "positive_int",
    "desktop_code_exec_timeout": "positive_int",
    "desktop_notebook_cell_timeout": "positive_int",
    "gpu_access": "bool",
}

# Provider credentials and endpoints: what onboarding collects.  /config
# persists these to the secrets store, not to the plain settings file.
CREDENTIAL_FIELDS: frozenset[str] = frozenset({field.field for field in PROVIDER_FIELDS})


def coerce_value(field_name: str, raw: str) -> object:
    """Convert one staged string to its config value; raises ``ValueError``."""
    kind = FIELD_KINDS.get(field_name)
    return raw.strip() if kind is None else _coerce(kind, raw)


def _coerce(kind: FieldKind, raw: str) -> object:
    value = raw.strip()
    if kind == "bool":
        return value == "true"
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
    # What the startup wizard's text input starts with while the value is unset.
    text_default: str = ""
    # Called with the staged values once this leaf's has changed; returns the
    # others that change with it (see ``stage``).
    on_change: Callable[[dict[str, str]], dict[str, str]] | None = None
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
        return self.options_and_reason(staged)[0]

    def options_and_reason(self, staged: dict[str, str]) -> tuple[list[ConfigOption], str | None]:
        """:meth:`options`, and why there are none when they couldn't be had
        (e.g. a server that doesn't answer), for the user."""
        if self.static_options is not None:
            return self.static_options, None
        if self.options_provider is None:
            return [], None
        try:
            return self.options_provider(staged), None
        except ModelListUnavailableError as exc:
            return [], str(exc)


def stage(leaf: ConfigLeaf, staged: dict[str, str], value: str) -> None:
    """Set *leaf*'s value in *staged*, and the values that change with it."""
    if staged.get(leaf.field) == value:
        return  # picked again: e.g. keep the model chosen for the provider
    staged[leaf.field] = value
    if leaf.on_change is not None:
        staged.update(leaf.on_change(staged))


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
    options = [ConfigOption(p.value, spec.label) for p, spec in PROVIDER_SPECS.items()]
    return sorted(options, key=lambda o: o.label.lower())


def _staged_spec(provider_field: str, staged: dict[str, str]) -> ProviderSpec | None:
    try:
        provider = Provider(staged.get(provider_field, ""))
    except ValueError:
        return None
    return regional_spec(provider, staged.get("aws_region"))


def _model_options_for(provider_field: str) -> Callable[[dict[str, str]], list[ConfigOption]]:
    def resolve(staged: dict[str, str]) -> list[ConfigOption]:
        spec = _staged_spec(provider_field, staged)
        if spec is None:
            return []
        if spec.model_lister is not None:
            settings = {
                rf.field: staged.get(rf.field) or rf.default or "" for rf in spec.required_fields
            }
            return [ConfigOption(model, model) for model in _load(spec.model_lister)(settings)]
        if not spec.has_catalog:
            return []
        models = sorted({spec.default_model, spec.default_secondary_model, *spec.other_models})
        return [ConfigOption(model, model) for model in models]

    return resolve


def _load(target: str) -> Callable[[dict[str, str]], list[str]]:
    """The function a spec names as ``"module:function"``."""
    module, function = target.split(":")
    loaded: Callable[[dict[str, str]], list[str]] = getattr(import_module(module), function)
    return loaded


def _default_model(provider_field: str, staged: dict[str, str]) -> str:
    """The default model of the provider staged in *provider_field*."""
    spec = _staged_spec(provider_field, staged)
    if spec is None:
        return ""
    return spec.default_model if provider_field == "provider" else spec.default_secondary_model


def _models_in_region(staged: dict[str, str]) -> dict[str, str]:
    """The default Bedrock models, in place of those kept in the other geography."""
    changes = {}
    for provider_field, model_field in (
        ("provider", "model"),
        ("secondary_provider", "secondary_model"),
    ):
        if staged.get(provider_field) != Provider.BEDROCK:
            continue
        default = _default_model(provider_field, staged)
        other = "us." if default.startswith("eu.") else "eu."
        if staged.get(model_field, "").startswith(other):
            changes[model_field] = default
    return changes


_ON_CHANGE = {"aws_region": _models_in_region}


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


def build_gpu_access_leaf() -> ConfigLeaf:
    return ConfigLeaf(
        field="gpu_access",
        kind="toggle",
        static_options=[
            ConfigOption("true", "On", "Sandboxed code can use this machine's GPU (Linux, macOS)"),
            ConfigOption("false", "Off", "Keep the GPU and its driver out of the sandbox"),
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


def build_provider_leaf(
    field_name: str, model_field: str, *, secondary_follows: bool = False
) -> ConfigLeaf:
    """A provider picker for *field_name*; picking one resets *model_field*
    to that provider's default. With *secondary_follows*, it also becomes the
    provider for small tasks, with its default model for them."""

    def on_change(staged: dict[str, str]) -> dict[str, str]:
        changes = {model_field: _default_model(field_name, staged)}
        if secondary_follows:
            changes |= secondary_like(staged, staged[field_name])
        return changes

    return ConfigLeaf(
        field=field_name,
        options_provider=_provider_options,
        on_change=on_change,
        validate=lambda value: missing_client_message(Provider(value)),
    )


def secondary_like(staged: dict[str, str], provider: str) -> dict[str, str]:
    """The values that make *provider* the one for small tasks."""
    chosen = {"secondary_provider": provider}
    return {
        **chosen,
        "secondary_model": _default_model("secondary_provider", {**staged, **chosen}),
    }


def build_model_leaf(field_name: str, provider_field: str) -> ConfigLeaf:
    """A model picker for *field_name*, offering the catalog of the provider
    staged in *provider_field*, or the models its server lists (free text when
    there are none)."""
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
        return "The URL should start with http:// or https://"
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
        on_change=_ON_CHANGE.get(field_name),
    )


def build_onboarding_leaf(field: RequiredField) -> ConfigLeaf:
    """A provider setting as the startup wizard asks for it, starting at its default."""
    return ConfigLeaf(
        field=field.field,
        static_options=[ConfigOption(value, label, value) for value, label in field.choices]
        or None,
        on_change=_ON_CHANGE.get(field.field),
        secret=field.secret,
        text_placeholder=f"{field.short_label}{' (optional)' if field.optional else ''}",
        text_default=field.default or "",
        allow_empty=field.optional,
        validate=_validate_url if field.is_url else None,
    )


def build_mcp_servers_leaf() -> ConfigLeaf:
    return ConfigLeaf(field="mcp_servers", kind="mcp_servers")


def _validate_folder(value: str) -> str | None:
    return None if Path(value).expanduser().is_dir() else f"There is no folder at {value}"


def build_skills_leaf() -> ConfigLeaf:
    return build_text_leaf(
        "skills_directory",
        "Path to skills folder (empty: none)",
        validate=_validate_folder,
    )


def build_agent_name_leaf() -> ConfigLeaf:
    return ConfigLeaf(field="name", text_placeholder="Agent name")


def build_worker_timeout_leaf() -> ConfigLeaf:
    return build_text_leaf(
        "worker_timeout_seconds", "Seconds (empty: no limit)", validate=_validate_positive_number
    )


def _provider_field_node(provider: Provider, field: RequiredField) -> ConfigNode:
    leaf = (
        build_api_key_leaf(field.field)
        if field.secret
        else build_text_leaf(
            field.field,
            field.placeholder,
            # Empty means unset, for the fields that can be.
            allow_empty=field.field in FIELD_KINDS,
            validate=_validate_url if field.is_url else None,
        )
    )
    # Keyed by provider too: providers may share a field (the server URL).
    return ConfigNode(key=f"{provider.value}.{field.field}", label=field.short_label, leaf=leaf)


def _provider_nodes() -> list[ConfigNode]:
    """Each provider's settings under its name, in the order of the provider picker."""
    groups = [
        (
            spec.label,
            provider.value,
            [_provider_field_node(provider, f) for f in spec.required_fields],
        )
        for provider, spec in PROVIDER_SPECS.items()
        if spec.required_fields
    ]
    nodes: list[ConfigNode] = []
    for label, key, settings in sorted(groups, key=lambda group: group[0].lower()):
        nodes += [ConfigNode(key=f"{key}_header", label=label, header=True), *settings]
    return nodes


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
                children=_provider_nodes(),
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
                    ConfigNode(key="gpu_access", label="GPU access", leaf=build_gpu_access_leaf()),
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
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return _format_number(value)
    return str(value)


def _config_value(cfg: OpenDataSciConfig, name: str) -> object:
    if name in DESKTOP_SETTINGS:
        return getattr(cfg.desktop, DESKTOP_SETTINGS[name])
    return getattr(cfg, name)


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
    }
    for field_name in {*FIELD_KINDS, *(required.field for required in PROVIDER_FIELDS)}:
        values[field_name] = _as_text(_config_value(cfg, field_name))
    return values


def diff_values(initial: dict[str, str], staged: dict[str, str]) -> dict[str, str]:
    """Only the keys whose value actually changed."""
    return {k: v for k, v in staged.items() if initial.get(k) != v}
