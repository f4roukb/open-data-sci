"""The LLM providers: everything that tells one from another.

Adding one takes a :class:`Provider` member, its entry in :data:`PROVIDER_SPECS`,
the constructor that entry names and, when it needs credentials of its own, their
fields in ``OpenDataSciConfig``. The config, the model factory and the TUI read
the rest from the entry.
"""

from dataclasses import dataclass, replace
from enum import StrEnum, auto
from types import MappingProxyType

SECONDARY_MAX_TOKENS = 4000
"""Caps a secondary model's output: its answers are short, but reasoning models
count their thinking too."""


class ModelListUnavailableError(Exception):
    """A server's models could not be listed; the message says why, for the user."""


class Provider(StrEnum):
    """Who serves a model.

    Attributes:
        ANTHROPIC: Anthropic's API.
        OPENAI: OpenAI's API.
        BEDROCK: Claude on AWS Bedrock.
        GEMINI: Google's Gemini API.
        VERTEXAI: Google Vertex AI.
        AZURE: Azure OpenAI.
        OLLAMA: Your Ollama server.
        OPENAI_COMPATIBLE_SERVER: Your server with OpenAI's API, e.g. vLLM.
    """

    ANTHROPIC = auto()
    OPENAI = auto()
    BEDROCK = auto()
    GEMINI = auto()
    VERTEXAI = auto()
    AZURE = auto()
    OLLAMA = auto()
    OPENAI_COMPATIBLE_SERVER = auto()


@dataclass(frozen=True)
class RequiredField:
    """A setting a provider needs: an ``OpenDataSciConfig`` field the user fills in."""

    field: str
    label: str
    # Its name where the provider's is already shown.
    short_label: str
    secret: bool = False
    is_url: bool = False
    default: str | None = None
    # An example value, shown while it is empty.
    placeholder: str = ""
    # The values the startup wizard offers, each with its label, instead of a text
    # input.  /config takes any value.
    choices: tuple[tuple[str, str], ...] = ()
    # If every one of these env vars is set, the provider authenticates another
    # way (e.g. Azure service principal) and doesn't need this field.
    skip_if_env: tuple[str, ...] = ()
    # May be left empty.  Asked for only along with the provider's other settings,
    # never on its own.
    optional: bool = False


@dataclass(frozen=True)
class ProviderSpec:
    """One provider."""

    label: str
    default_model: str
    default_secondary_model: str
    # The package extra that installs its client; ``None`` if the package has it.
    extra: str | None
    # "module:function" called with the model's name, ``secondary`` and the config's
    # ``required_fields``, by name. Imported when the provider is used, as its client
    # may not be installed.
    constructor: str
    # "module:function" marking the system prompt for caching, for providers that
    # don't cache prompt prefixes by themselves.
    prompt_cacher: str | None = None
    # The module its client comes in, when an extra always has to install it.
    client_module: str | None = None
    required_fields: tuple[RequiredField, ...] = ()
    # Models users can pick besides the defaults.
    other_models: tuple[str, ...] = ()
    # Whether users pick from known models, rather than type what their server has.
    has_catalog: bool = True
    # "module:function" listing the models a server has, called with the values
    # of ``required_fields`` (defaults filled in).  Raises ``ModelListUnavailableError``
    # when the server can't say.
    model_lister: str | None = None


_ANTHROPIC_KEY = RequiredField("anthropic_api_key", "Anthropic API key", "API key", secret=True)
_OPENAI_KEY = RequiredField("openai_api_key", "OpenAI API key", "API key", secret=True)
_GOOGLE_KEY = RequiredField("google_api_key", "Google API key", "API key", secret=True)
_AZURE_KEY = RequiredField(
    "azure_api_key",
    "Azure OpenAI API key",
    "API key",
    secret=True,
    skip_if_env=("AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET"),
)
_AZURE_ENDPOINT = RequiredField(
    "azure_endpoint",
    "Azure OpenAI endpoint URL",
    "Endpoint",
    is_url=True,
    placeholder="https://my-resource.openai.azure.com",
)
# No default: it decides where the data is processed, so the user has to say.
_AWS_REGION = RequiredField(
    "aws_region",
    "AWS region",
    "Region",
    placeholder="e.g. us-east-1 or eu-west-1",
    choices=(("us-east-1", "US"), ("eu-west-1", "EU")),
)
_GCP_PROJECT = RequiredField(
    "google_cloud_project", "GCP project ID", "Project", placeholder="GCP project ID"
)
_GCP_LOCATION = RequiredField(
    "google_cloud_location",
    "Vertex AI location",
    "Location",
    default="us-central1",
    placeholder="e.g. us-central1",
)

# Where each self-hosted server listens unless ``llm_server_base_url`` says otherwise.
OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434"
OPENAI_COMPATIBLE_DEFAULT_BASE_URL = "http://localhost:8000/v1"
# Ollama and the OpenAI-compatible server share ``llm_server_base_url``.
_OLLAMA_URL = RequiredField(
    "llm_server_base_url",
    "Ollama server URL",
    "Server URL",
    is_url=True,
    default=OLLAMA_DEFAULT_BASE_URL,
    placeholder=f"Empty: {OLLAMA_DEFAULT_BASE_URL}",
)
_OPENAI_COMPATIBLE_URL = RequiredField(
    "llm_server_base_url",
    "OpenAI-compatible server URL",
    "Server URL",
    is_url=True,
    default=OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
    placeholder=f"Empty: {OPENAI_COMPATIBLE_DEFAULT_BASE_URL}",
)
_OPENAI_COMPATIBLE_KEY = RequiredField(
    "llm_server_api_key",
    "OpenAI-compatible server API key",
    "API key",
    secret=True,
    optional=True,
)

PROVIDER_SPECS: MappingProxyType[Provider, ProviderSpec] = MappingProxyType(
    {
        Provider.ANTHROPIC: ProviderSpec(
            label="Anthropic",
            default_model="claude-opus-5-6",
            default_secondary_model="claude-haiku-5-5",
            other_models=("claude-sonnet-5-6", "claude-opus-5-5", "claude-sonnet-5-5"),
            extra="anthropic",
            constructor="opendatasci.models.anthropic:create_anthropic_model",
            client_module="langchain_anthropic",
            prompt_cacher="opendatasci.models.anthropic:cached_system_prompt",
            required_fields=(_ANTHROPIC_KEY,),
        ),
        Provider.OPENAI: ProviderSpec(
            label="OpenAI",
            default_model="gpt-6.2-sol",
            default_secondary_model="gpt-6-luna",
            extra=None,
            constructor="opendatasci.models.openai:create_openai_model",
            required_fields=(_OPENAI_KEY,),
        ),
        Provider.BEDROCK: ProviderSpec(
            label="AWS Bedrock",
            default_model="us.anthropic.claude-opus-5-6",
            default_secondary_model="us.anthropic.claude-haiku-5-5",
            other_models=(
                "us.anthropic.claude-sonnet-5-6",
                "us.anthropic.claude-opus-5-5",
                "us.anthropic.claude-sonnet-5-5",
            ),
            extra="aws",
            constructor="opendatasci.models.aws:create_bedrock_model",
            client_module="langchain_aws",
            prompt_cacher="opendatasci.models.aws:cached_system_prompt",
            required_fields=(_AWS_REGION,),
        ),
        Provider.GEMINI: ProviderSpec(
            label="Google",
            default_model="gemini-4-hydrogen",
            default_secondary_model="gemini-3.5-flash-lite",
            extra="gemini",
            constructor="opendatasci.models.google:create_gemini_model",
            client_module="langchain_google_genai",
            required_fields=(_GOOGLE_KEY,),
        ),
        Provider.VERTEXAI: ProviderSpec(
            label="Google Vertex AI",
            default_model="gemini-4-hydrogen",
            default_secondary_model="gemini-3.5-flash-lite",
            extra="gcp",
            constructor="opendatasci.models.google:create_vertexai_model",
            client_module="langchain_google_genai",
            required_fields=(_GCP_PROJECT, _GCP_LOCATION),
        ),
        Provider.AZURE: ProviderSpec(
            label="Azure OpenAI",
            default_model="gpt-6.2-sol",
            default_secondary_model="gpt-6-luna",
            extra="azure",
            constructor="opendatasci.models.microsoft:create_azure_model",
            required_fields=(_AZURE_KEY, _AZURE_ENDPOINT),
        ),
        Provider.OLLAMA: ProviderSpec(
            label="Ollama",
            default_model="qwen3.5:9b",
            default_secondary_model="qwen3.5:9b",
            extra="ollama",
            constructor="opendatasci.models.local:create_ollama_model",
            client_module="langchain_ollama",
            required_fields=(_OLLAMA_URL,),
            has_catalog=False,
        ),
        Provider.OPENAI_COMPATIBLE_SERVER: ProviderSpec(
            label="OpenAI-compatible server",
            default_model="Qwen/Qwen3.5-4B",
            default_secondary_model="Qwen/Qwen3.5-4B",
            extra=None,
            constructor="opendatasci.models.local:create_openai_compatible_model",
            required_fields=(_OPENAI_COMPATIBLE_URL, _OPENAI_COMPATIBLE_KEY),
            has_catalog=False,
            model_lister="opendatasci.models.local:list_openai_compatible_models",
        ),
    }
)

# The models Bedrock keeps in the EU.  It has no "eu." profile for Opus 5.6 and
# Sonnet 5.6: an EU region reaches them through "global." only, which may process
# the data anywhere.
_BEDROCK_EU = replace(
    PROVIDER_SPECS[Provider.BEDROCK],
    default_model="eu.anthropic.claude-opus-5-5",
    default_secondary_model="eu.anthropic.claude-haiku-5-5",
    other_models=("eu.anthropic.claude-sonnet-5-5",),
)


def regional_spec(provider: Provider, aws_region: str | None) -> ProviderSpec:
    """*provider*'s spec, with the models that keep the data where *aws_region* is."""
    if provider is Provider.BEDROCK and (aws_region or "").startswith("eu-"):
        return _BEDROCK_EU
    return PROVIDER_SPECS[provider]


def self_hosted_url(provider: Provider, base_url: str | None) -> str | None:
    """Where *provider*'s server listens when the user runs it, ``None`` for the others."""
    default = {
        Provider.OLLAMA: OLLAMA_DEFAULT_BASE_URL,
        Provider.OPENAI_COMPATIBLE_SERVER: OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
    }.get(provider)
    return default and (base_url or default)
