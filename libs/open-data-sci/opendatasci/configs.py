"""Configuration for OpenDataSci."""

import logging
import sys
from pathlib import Path
from typing import Any, List, Mapping

import yaml
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    EnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from opendatasci._utils.domain_utils import is_domain_pattern
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.entities.modes import OpenDataSciMode
from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.entities.providers import PROVIDER_SPECS, Provider, regional_spec
from opendatasci.entities.sagemaker import SageMakerProjectSpec

__all__ = ["DesktopConfig", "OpenDataSciConfig", "OpenDataSciMode", "OperatingSystem"]

logger = logging.getLogger(__name__)

ENV_PREFIX = "OPENDATASCI_"
"""Starts the environment variables of the settings that have no vendor name of
their own, so they don't clash with the host app's."""


BUILTIN_SKILLS_DIRECTORY = Path(__file__).resolve().parent / "resources" / "skills"
"""The skills bundled with the package."""

# Hosts the built-in skills fetch data from (clone repos, download models and
# datasets, read papers, quotes). Packages install outside the sandbox, through
# install_from_pypi, so PyPI isn't needed here.
DEFAULT_SANDBOX_ALLOWED_DOMAINS: tuple[str, ...] = (
    "github.com",
    "*.github.com",
    "*.githubusercontent.com",
    "huggingface.co",
    "*.huggingface.co",
    "*.hf.co",
    "arxiv.org",
    "export.arxiv.org",
    "*.finance.yahoo.com",
    "fc.yahoo.com",
)


class _Settings(BaseSettings):
    """What the config and its sections have in common."""

    model_config = SettingsConfigDict(
        frozen=True,
        populate_by_name=True,
        env_prefix=ENV_PREFIX,
        env_ignore_empty=True,
        env_file=".env",
        # A misspelled setting is an error: an argument, or a prefixed name in
        # .env, whose other entries are the host app's.
        extra="forbid",
        # What an error is about may be a secret.
        hide_input_in_errors=True,
    )

    @classmethod
    def env_name(cls, field: str) -> str:
        """The environment variable that sets *field*: the vendor's own name for
        credentials and endpoints (``OPENAI_API_KEY``), ``OPENDATASCI_<FIELD>``
        for the rest."""
        alias = cls.model_fields[field].validation_alias
        return alias if isinstance(alias, str) else f"{ENV_PREFIX}{field.upper()}"

    def _given(self) -> dict[str, object]:
        """The settings that were given, not left to their default."""
        return {name: getattr(self, name) for name in self.model_fields_set}


def _without_commands(values: dict[str, Any], servers: object) -> dict[str, Any]:
    """*values*, read from the environment or ``.env``, refused if a server of
    *servers*, its MCP servers, runs a command.

    A ``.env`` in the workspace can be written by the agent, or come with a
    downloaded project: it must not run programs outside the sandbox. The
    environment counts too, for the terminal app loads ``.env`` into it.
    """
    if isinstance(servers, list) and any(isinstance(s, dict) and "command" in s for s in servers):
        raise ValueError(
            "An MCP server that runs a command can't be set by an environment variable or .env: "
            "add it in /config, ~/.opendatasci/integrations/mcp.json or a --config file"
        )
    return values


class _DesktopEnvSource(EnvSettingsSource):
    def __call__(self) -> dict[str, Any]:
        values = super().__call__()
        return _without_commands(values, values.get("mcp_servers"))


class _DesktopDotEnvSource(DotEnvSettingsSource):
    def __call__(self) -> dict[str, Any]:
        values = super().__call__()
        return _without_commands(values, values.get("mcp_servers"))


class DesktopConfig(_Settings):
    """The settings only the desktop agent has, in ``OpenDataSciConfig.desktop``.

    Like the others, they can be set by environment variables or a ``.env`` file,
    as ``OPENDATASCI_<FIELD>``, except for the two timeouts (names in parentheses).

    Attributes:
        code_exec_timeout: Maximum seconds allowed for a single code-execution
                         run in the sandbox
                         (``OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT``).  Defaults
                         to ``1800`` (30 minutes).
        notebook_cell_timeout: Maximum seconds a notebook cell may run in the
                         sandbox before it is interrupted
                         (``OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT``).
                         Defaults to ``1800`` (30 minutes).
        sandbox_allowed_domains: Domains code in the sandbox may reach: host
                         names, or ``*.example.com`` for its subdomains (not
                         ``example.com`` itself).  Defaults to GitHub, Hugging
                         Face, arXiv and Yahoo Finance.  The agent asks the
                         user before reaching any other, for the rest of the
                         session; list a domain here to allow it for good.
        gpu_access:      Let sandboxed code use the machine's GPU or NPU (Linux
                         and macOS; on Windows nothing keeps it from them).
                         Defaults to ``True``.
        deep_learning:   Include the deep-learning frameworks (PyTorch, JAX,
                         ...) in the Python environment.  A large download.
        database_connections: Name → URL of each PostgreSQL or MySQL database the agent
                         may query.  Queries run outside the sandbox; the
                         agent sees only the names.
        mcp_servers:     MCP servers the agent may connect to, at a ``url`` or
                         by running a ``command``, which environment variables
                         and ``.env`` can't give.  Each server's tools are
                         (re)discovered every turn.
        sagemaker_project: The Amazon SageMaker Unified Studio project the
                         agent may run notebooks in, with the user's approval.
                         Needs the ``aws`` extra.
    """

    # The rest of .env is for OpenDataSciConfig, which rejects misspelled names.
    model_config = SettingsConfigDict(dotenv_filtering="only_existing")

    code_exec_timeout: int = Field(
        default=1800, gt=0, validation_alias=f"{ENV_PREFIX}DESKTOP_CODE_EXEC_TIMEOUT"
    )
    notebook_cell_timeout: int = Field(
        default=1800, gt=0, validation_alias=f"{ENV_PREFIX}DESKTOP_NOTEBOOK_CELL_TIMEOUT"
    )
    sandbox_allowed_domains: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SANDBOX_ALLOWED_DOMAINS)
    )
    gpu_access: bool = Field(default=True)
    deep_learning: bool = Field(default=False)
    database_connections: dict[str, SecretStr] = Field(default_factory=dict)
    mcp_servers: List[MCPServerSpec] = Field(default_factory=list)
    sagemaker_project: SageMakerProjectSpec | None = Field(default=None)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        assert isinstance(dotenv_settings, DotEnvSettingsSource)
        dotenv = _DesktopDotEnvSource(settings_cls, env_file=dotenv_settings.env_file)
        return init_settings, _DesktopEnvSource(settings_cls), dotenv, file_secret_settings

    @field_validator("sandbox_allowed_domains")
    @classmethod
    def _check_domains(cls, domains: list[str]) -> list[str]:
        """As the sandbox runtime would, which is only once the agent starts."""
        for domain in domains:
            if not is_domain_pattern(domain):
                raise ValueError(
                    f"{domain!r} is not a domain: give a host name such as 'example.com', "
                    "or '*.example.com' for its subdomains, without 'https://', port or path"
                )
        return domains


DESKTOP_SETTINGS: dict[str, str] = {
    DesktopConfig.env_name(field).removeprefix(ENV_PREFIX).lower(): field
    for field in DesktopConfig.model_fields
}
"""The ``DesktopConfig`` field of each flat name: the environment variable's,
without its prefix and in lower case. The terminal app's files use these too."""


def _desktop_mcp_servers(values: dict[str, Any]) -> object:
    desktop = values.get("desktop")
    return desktop.get("mcp_servers") if isinstance(desktop, dict) else None


class _EnvSource(EnvSettingsSource):
    def __call__(self) -> dict[str, Any]:
        values = super().__call__()
        return _without_commands(values, _desktop_mcp_servers(values))


class _DotEnvSource(DotEnvSettingsSource):
    """``.env`` without the desktop settings, which ``DesktopConfig`` reads."""

    def __call__(self) -> dict[str, Any]:
        values = {k: v for k, v in super().__call__().items() if k not in DESKTOP_SETTINGS}
        return _without_commands(values, _desktop_mcp_servers(values))


class OpenDataSciConfig(_Settings):
    """Configuration for OpenDataSci.

    All fields can be set via environment variables or a ``.env`` file: credentials
    and endpoints by their vendor's name (shown in parentheses), the others by
    ``OPENDATASCI_<FIELD>``, e.g. ``OPENDATASCI_MODEL`` (see :meth:`env_name`).
    Unknown arguments are rejected.  Credentials are given as plain strings and
    kept as ``SecretStr``, so that printing or dumping the config doesn't show
    them; read one with ``get_secret_value()``.  Pass an instance to
    :func:`create_desktop_agent` or :class:`Agent` to apply custom settings.

    Attributes:
        mode:            Where the agent runs: ``"desktop"`` (the default), on
                         the user's own machine, or ``"cloud"``, served to
                         others.  :func:`create_desktop_agent` needs
                         ``"desktop"``.
        provider:        LLM provider for the primary model.  One of
                         ``"anthropic"``, ``"openai"``, ``"bedrock"``,
                         ``"gemini"``, ``"vertexai"``, ``"azure"``,
                         ``"ollama"``, ``"openai_compatible_server"`` (any
                         self-hosted OpenAI-compatible server, e.g. vLLM).
        model:           Provider-specific model identifier.  Falls back to a
                         sensible default per provider when not set.
        secondary_provider: LLM provider for the secondary (auxiliary) model.
                         Defaults to ``provider``.  Set it to mix backends —
                         e.g. Anthropic for the primary model and OpenAI for
                         summarisation.
        secondary_model: Model identifier for lightweight tasks such as memory
                         summarisation.  Falls back to a sensible default per
                         provider when not set.
        anthropic_api_key: API key for Anthropic (``ANTHROPIC_API_KEY``).
        openai_api_key:    API key for OpenAI (``OPENAI_API_KEY``).
        google_api_key:    API key for Google Gemini (``GOOGLE_API_KEY``).
        azure_api_key:     API key for Azure OpenAI (``AZURE_OPENAI_API_KEY``).
                           Omit when using service-principal auth instead.
        aws_region:        AWS region for Bedrock, which requires it.  In an EU
                           region (``eu-*``) the default models are those Bedrock
                           keeps in the EU (``eu.anthropic.*``).
        google_cloud_project:  GCP project ID for Vertex AI
                           (``GOOGLE_CLOUD_PROJECT``).
        google_cloud_location: Vertex AI region / location
                           (``GOOGLE_CLOUD_LOCATION``).
        azure_endpoint:    Azure OpenAI resource endpoint URL
                           (``AZURE_OPENAI_ENDPOINT``).  Required when
                           ``provider`` is ``"azure"``.
        llm_server_base_url: Base URL for self-hosted providers.  Required for
                           ``"ollama"`` and ``"openai_compatible_server"``;
                           falls back to ``http://localhost:11434`` and
                           ``http://localhost:8000/v1`` respectively when
                           not set.
        llm_server_api_key: API key for an OpenAI-compatible server started
                           with one (e.g. vLLM's ``--api-key``).  Optional.
        name:            Display name of the agent.  Defaults to ``"Sai"``.
        skills_directory: Path to a directory of custom skills in the
                         Agent Skills format, one ``<name>/SKILL.md`` folder
                         per skill.  Loaded in addition to the built-in
                         skills; custom skills override built-ins of the same
                         name.
        builtin_skills_directory: Path to the built-in skills bundled with
                         the package.  Override only if you need to replace
                         the defaults entirely.
        worker_timeout_seconds: Maximum seconds each worker the agent waits
                         for may run; the results of the others are kept.
                         ``None`` disables the timeout.  Defaults to ``300.0``
                         (5 minutes).
        autocompaction_threshold: Token count after which the agent's
                         context is compacted mid-turn (during a single turn's
                         reasoning/acting loop).  Must be strictly positive.
                         Defaults to ``250000``.
        fetch_url_credentials: Credentials ``fetch_url`` sends, as the
                         value of the ``Authorization`` header, keyed by host
                         pattern as for ``desktop.sandbox_allowed_domains``, e.g.
                         ``{"api.github.com": "Bearer <token>"}``.  Sent only
                         to matching hosts, never to the sandbox.
        desktop:         Settings of :func:`create_desktop_agent` only, see
                         :class:`DesktopConfig`.  An :class:`Agent` you wire
                         yourself gets its sandbox, MCP servers, ... directly.

    Cloud authentication (environment variables read by the underlying SDKs):

    **AWS Bedrock** — boto3 credential chain (pick one):

    - Long-lived IAM key: ``AWS_ACCESS_KEY_ID`` + ``AWS_SECRET_ACCESS_KEY``
    - Temporary STS credentials: add ``AWS_SESSION_TOKEN`` to the above.
    - EC2 / ECS / Lambda: credentials are fetched automatically from the
      instance metadata service; no env vars required.

    **Google Vertex AI** — Application Default Credentials chain (pick one):

    - Service account JSON key: set ``GOOGLE_APPLICATION_CREDENTIALS`` to
      the path of the key file; also set ``GOOGLE_CLOUD_PROJECT``.
    - User credentials: run ``gcloud auth application-default login``.
    - Cloud Run / GCE / GKE: credentials are fetched automatically;
      ``GOOGLE_CLOUD_PROJECT`` is still required.

    **Azure OpenAI** — API key *or* service principal (not both):

    - API key: ``AZURE_OPENAI_API_KEY``
    - Service principal: set ``AZURE_TENANT_ID``, ``AZURE_CLIENT_ID``, and
      ``AZURE_CLIENT_SECRET``.
    """

    model_config = SettingsConfigDict(dotenv_filtering="match_prefix")

    # ── Where the agent runs ──────────────────────────────────────────────────
    mode: OpenDataSciMode = Field(default=OpenDataSciMode.DESKTOP)

    # ── Model selection ───────────────────────────────────────────────────────
    provider: Provider = Field(default=Provider.ANTHROPIC)
    model: str = Field(default=PROVIDER_SPECS[Provider.ANTHROPIC].default_model)
    secondary_provider: Provider = Field(default=Provider.ANTHROPIC)
    secondary_model: str = Field(default=PROVIDER_SPECS[Provider.ANTHROPIC].default_secondary_model)

    # ── Per-provider API keys (loaded from env via alias) ─────────────────────
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    azure_api_key: SecretStr | None = Field(default=None, validation_alias="AZURE_OPENAI_API_KEY")

    # ── Cloud region / location ───────────────────────────────────────────────
    aws_region: str | None = Field(default=None)
    google_cloud_project: str | None = Field(default=None, validation_alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str | None = Field(
        default=None, validation_alias="GOOGLE_CLOUD_LOCATION"
    )

    # ── Azure-specific ────────────────────────────────────────────────────────
    azure_endpoint: str | None = Field(default=None, validation_alias="AZURE_OPENAI_ENDPOINT")

    # ── Self-hosted endpoint (Ollama / OpenAI-compatible server) ──────────────
    llm_server_base_url: str | None = Field(default=None)
    llm_server_api_key: SecretStr | None = Field(default=None)

    # ── Agent Customization ───────────────────────────────────────────────────────
    name: str = Field(default="Sai")

    # ── Web ───────────────────────────────────────────────────────────────────
    # Host pattern → Authorization header fetch_url sends there. The sandbox never sees them.
    fetch_url_credentials: dict[str, SecretStr] = Field(default_factory=dict)

    # ── Tools ─────────────────────────────────────────────────────────────────
    # Built-in tools turned off, and turned on, in /config > Tools. A tool in
    # neither is as shipped. Turned on keeps a tool even if a release ships it
    # off, but never gives the agent one whose requirement is missing (e.g.
    # query_database without database connections).
    disabled_tools: list[str] = Field(default_factory=list)
    enabled_tools: list[str] = Field(default_factory=list)

    # ── Context management ───────────────────────────────────────────────────────
    autocompaction_threshold: int = Field(
        default=250_000,
        gt=0,
        description="Token count after which the agent's context is compacted mid-turn. Only applies in execution mode.",
    )

    # ── Skills ───────────────────────────────────────────────────────────────────
    skills_directory: Path | None = Field(
        default=None,
    )
    builtin_skills_directory: Path = Field(
        default=BUILTIN_SKILLS_DIRECTORY,
    )

    # ── Worker configuration ───────────────────────────────────────────────────────
    worker_timeout_seconds: float | None = Field(default=300.0, gt=0)

    # ── Desktop ───────────────────────────────────────────────────────────────────
    desktop: DesktopConfig = Field(default_factory=DesktopConfig)

    @property
    def operating_system(self) -> OperatingSystem | None:
        """The user's operating system in desktop mode. ``None`` in cloud mode,
        and on a system OpenDataSci doesn't support."""
        if self.mode is not OpenDataSciMode.DESKTOP:
            return None
        return {
            "linux": OperatingSystem.LINUX,
            "darwin": OperatingSystem.MACOS,
            "win32": OperatingSystem.WINDOWS,
        }.get(sys.platform)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        assert isinstance(dotenv_settings, DotEnvSettingsSource)
        dotenv = _DotEnvSource(settings_cls, env_file=dotenv_settings.env_file)
        return init_settings, _EnvSource(settings_cls), dotenv, file_secret_settings

    @model_validator(mode="before")
    @classmethod
    def _reject_moved_settings(cls, data: Any) -> Any:
        if isinstance(data, dict) and (moved := [k for k in data if k in DESKTOP_SETTINGS]):
            raise ValueError(
                "These settings are now in the desktop section: "
                + ", ".join(f"{name} is desktop.{DESKTOP_SETTINGS[name]}" for name in moved)
            )
        return data

    @model_validator(mode="after")
    def _validate_providers(self) -> "OpenDataSciConfig":
        # What is not given explicitly (constructor, YAML or env) follows the
        # provider, whose credentials are the ones the user has: the field
        # defaults are Anthropic's, whose model IDs other providers reject.
        if "secondary_provider" not in self.model_fields_set:
            object.__setattr__(self, "secondary_provider", self.provider)
        if "model" not in self.model_fields_set:
            spec = regional_spec(self.provider, self.aws_region)
            object.__setattr__(self, "model", spec.default_model)
        if "secondary_model" not in self.model_fields_set:
            spec = regional_spec(self.secondary_provider, self.aws_region)
            object.__setattr__(self, "secondary_model", spec.default_secondary_model)
        return self

    def updated(self, changes: Mapping[str, object]) -> "OpenDataSciConfig":
        """A copy with *changes* (field name → value), validated like a new config.

        The other fields that were given keep their value; those left to their
        default are worked out again, such as the model of a new provider.  A
        mapping for ``desktop`` changes only the settings it names.
        """
        changes = dict(changes)
        if isinstance(desktop := changes.get("desktop"), Mapping):
            changes["desktop"] = {**self.desktop._given(), **desktop}
        return self.model_validate({**self._given(), **changes})

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OpenDataSciConfig":
        """Load an ``OpenDataSciConfig`` from a YAML file.

        The file must be a YAML mapping whose keys match ``OpenDataSciConfig``
        field names.  Unknown keys are ignored with a warning, so config files
        written for other versions keep loading.  Environment variables are
        still applied for any field not present in the file.

        Raises:
            ValueError: If the file does not contain a mapping, or a value is invalid.
        """
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}

        if not isinstance(data, dict):
            raise ValueError(
                f"YAML config at '{path}' must be a mapping (key: value pairs), "
                f"got {type(data).__name__}"
            )

        # Only warn about unknown keys, so config files written for other
        # versions (e.g. containing removed fields) keep loading. A setting that
        # moved to the desktop section is kept, for the error saying so.
        known = {k: v for k, v in data.items() if k in cls.model_fields or k in DESKTOP_SETTINGS}
        unknown = [str(k) for k in data if k not in known]
        if isinstance(desktop := known.get("desktop"), dict):
            known["desktop"] = {k: v for k, v in desktop.items() if k in DesktopConfig.model_fields}
            unknown += [f"desktop.{k}" for k in desktop if k not in known["desktop"]]
        if unknown:
            logger.warning("Ignoring unknown settings in %s: %s", path, ", ".join(unknown))

        return cls(**known)
