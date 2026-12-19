"""Configuration for OpenDataSci."""

import logging
from enum import StrEnum
from pathlib import Path
from typing import List, Mapping

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from opendatasci.models.providers import PROVIDER_SPECS, Provider
from opendatasci.tools.mcp import MCPServerSpec

__all__ = ["OpenDataSciConfig", "OpenDataSciMode"]

logger = logging.getLogger(__name__)

ENV_PREFIX = "OPENDATASCI_"
"""Starts the environment variables of the settings that have no vendor name of
their own, so they don't clash with the host app's."""


class OpenDataSciMode(StrEnum):
    """Where an agent runs. A skill can be restricted to some modes
    (``metadata.opendatasci-modes``), and a skill store built for a mode offers
    only the skills available in it."""

    # On the user's own machine (the TUI, a script, a notebook): see create_desktop_agent.
    DESKTOP = "desktop"
    # Served to others from a hosted deployment.
    CLOUD = "cloud"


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


class OpenDataSciConfig(BaseSettings):
    """Configuration for OpenDataSci.

    All fields can be set via environment variables or a ``.env`` file: credentials
    and endpoints by their vendor's name (shown in parentheses), the others by
    ``OPENDATASCI_<FIELD>``, e.g. ``OPENDATASCI_MODEL`` (see :meth:`env_name`).
    Unknown arguments are rejected.  Credentials are given as plain strings and
    kept as ``SecretStr``, so that printing or dumping the config doesn't show
    them; read one with ``get_secret_value()``.  Pass an instance to
    :func:`create_desktop_agent` or :class:`Agent` to apply custom settings.

    Attributes:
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
        openai_api_key:    API key for OpenAI and OpenAI-compatible servers
                           (``OPENAI_API_KEY``).
        google_api_key:    API key for Google Gemini (``GOOGLE_API_KEY``).
        azure_api_key:     API key for Azure OpenAI (``AZURE_OPENAI_API_KEY``).
                           Omit when using service-principal auth instead.
        aws_region:        AWS region for Bedrock.  Defaults to ``"us-east-1"``.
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
        name:            Display name of the agent.  Defaults to ``"Sai"``.
        mcp_servers:     MCP servers a desktop agent may connect to; other
                         agents get theirs from an injected
                         ``BaseMCPServerStore``.  Only the ``http``
                         and ``sse`` transports are supported; each server's
                         tools are (re)discovered every turn.
        skills_directory: Path to a directory of custom skills in the
                         Agent Skills format, one ``<name>/SKILL.md`` folder
                         per skill.  Loaded in addition to the built-in
                         skills; custom skills override built-ins of the same
                         name.
        builtin_skills_directory: Path to the built-in skills bundled with
                         the package.  Override only if you need to replace
                         the defaults entirely.
        worker_timeout_seconds: Maximum seconds to wait for all spawned
                         workers to finish.  ``None`` disables the timeout.
                         Defaults to ``300.0`` (5 minutes).
        autocompaction_threshold: Token count after which the agent's
                         context is compacted mid-turn (during a single turn's
                         reasoning/acting loop).  Must be strictly positive.
                         Defaults to ``250000``.
        desktop_code_exec_timeout: Maximum seconds allowed for a single
                         code-execution run in the desktop sandbox.  Defaults
                         to ``1800`` (30 minutes).
        desktop_notebook_cell_timeout: Maximum seconds a notebook cell may
                         run in the desktop sandbox before it is interrupted.
                         Defaults to ``1800`` (30 minutes).
        sandbox_allowed_domains: Domains code in the desktop sandbox may
                         reach: host names, or ``*.example.com`` for its
                         subdomains (not ``example.com`` itself).  Defaults to GitHub, Hugging
                         Face, arXiv and Yahoo Finance.  The agent asks the
                         user before reaching any other, for the rest of the
                         session; list a domain here to allow it for good.
        fetch_url_credentials: Credentials ``fetch_url`` sends, as the
                         value of the ``Authorization`` header, keyed by host
                         pattern as for ``sandbox_allowed_domains``, e.g.
                         ``{"api.github.com": "Bearer <token>"}``.  Sent only
                         to matching hosts, never to the sandbox.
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

    model_config = SettingsConfigDict(
        frozen=True,
        populate_by_name=True,
        env_prefix=ENV_PREFIX,
        env_ignore_empty=True,
        env_file=".env",
        # A misspelled setting is an error: an argument, or a prefixed name in
        # .env, whose other entries are the host app's.
        extra="forbid",
        dotenv_filtering="match_prefix",
        # What an error is about may be a secret.
        hide_input_in_errors=True,
    )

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
    aws_region: str = Field(default="us-east-1")
    google_cloud_project: str | None = Field(default=None, validation_alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str | None = Field(
        default=None, validation_alias="GOOGLE_CLOUD_LOCATION"
    )

    # ── Azure-specific ────────────────────────────────────────────────────────
    azure_endpoint: str | None = Field(default=None, validation_alias="AZURE_OPENAI_ENDPOINT")

    # ── Self-hosted endpoint (Ollama / OpenAI-compatible server) ──────────────
    llm_server_base_url: str | None = Field(default=None)

    # ── Agent Customization ───────────────────────────────────────────────────────
    name: str = Field(default="Sai")

    # ── MCP ───────────────────────────────────────────────────────────
    mcp_servers: List[MCPServerSpec] = Field(default_factory=list)

    # ── Databases ─────────────────────────────────────────────────────────────
    # Name → SQLAlchemy URL of each database the agent may query (desktop only).
    # Queries run outside the sandbox; the agent sees only the names.
    database_connections: dict[str, SecretStr] = Field(default_factory=dict)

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

    # Include the deep-learning frameworks (PyTorch, JAX, ...) in the desktop Python
    # environment, and let sandboxed code use the machine's GPU. Large download.
    deep_learning: bool = Field(default=False)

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
    worker_timeout_seconds: float | None = Field(
        default=300.0,
    )

    # ── Sandbox ───────────────────────────────────────────────────────────────────
    desktop_code_exec_timeout: int = Field(
        default=1800,  # 30 minutes
        gt=0,
        description="Maximum seconds allowed for a single code-execution run in the desktop sandbox.",
    )
    desktop_notebook_cell_timeout: int = Field(
        default=1800,  # 30 minutes
        gt=0,
        description="Maximum seconds a notebook cell may run in the desktop sandbox.",
    )
    sandbox_allowed_domains: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SANDBOX_ALLOWED_DOMAINS),
        description="Domains code in the desktop sandbox may reach without asking.",
    )

    @model_validator(mode="after")
    def _validate_providers(self) -> "OpenDataSciConfig":
        # What is not given explicitly (constructor, YAML or env) follows the
        # provider, whose credentials are the ones the user has: the field
        # defaults are Anthropic's, whose model IDs other providers reject.
        if "secondary_provider" not in self.model_fields_set:
            object.__setattr__(self, "secondary_provider", self.provider)
        if "model" not in self.model_fields_set:
            object.__setattr__(self, "model", PROVIDER_SPECS[self.provider].default_model)
        if "secondary_model" not in self.model_fields_set:
            object.__setattr__(
                self,
                "secondary_model",
                PROVIDER_SPECS[self.secondary_provider].default_secondary_model,
            )
        return self

    def updated(self, changes: Mapping[str, object]) -> "OpenDataSciConfig":
        """A copy with *changes* (field name → value), validated like a new config.

        The other fields that were given keep their value; those left to their
        default are worked out again, such as the model of a new provider.
        """
        given = {name: getattr(self, name) for name in self.model_fields_set}
        return self.model_validate({**given, **changes})

    @classmethod
    def env_name(cls, field: str) -> str:
        """The environment variable that sets *field*: the vendor's own name for
        credentials and endpoints (``OPENAI_API_KEY``), ``OPENDATASCI_<FIELD>``
        for the rest."""
        alias = cls.model_fields[field].validation_alias
        return alias if isinstance(alias, str) else f"{ENV_PREFIX}{field.upper()}"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "OpenDataSciConfig":
        """Load an ``OpenDataSciConfig`` from a YAML file.

        The file must be a YAML mapping whose keys match ``OpenDataSciConfig``
        field names.  Unknown keys are ignored with a warning, so config files
        written for other versions keep loading.  Environment variables are
        still applied for any field not present in the file.

        Raises:
            ImportError: If PyYAML is not installed.
            ValueError: If the file does not contain a mapping.
        """
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load YAML config files. Install it with: pip install pyyaml"
            ) from exc

        with open(path) as fh:
            data = yaml.safe_load(fh) or {}

        if not isinstance(data, dict):
            raise ValueError(
                f"YAML config at '{path}' must be a mapping (key: value pairs), "
                f"got {type(data).__name__}"
            )

        # Only warn about unknown keys, so config files written for other
        # versions (e.g. containing removed fields) keep loading.
        known = {k: v for k, v in data.items() if k in cls.model_fields}
        if unknown := [str(k) for k in data if k not in cls.model_fields]:
            logger.warning("Ignoring unknown settings in %s: %s", path, ", ".join(unknown))

        return cls(**known)
