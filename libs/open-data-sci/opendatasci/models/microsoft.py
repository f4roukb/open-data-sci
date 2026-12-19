from typing import Callable

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import SECONDARY_MAX_TOKENS

# Stable routing hint for Azure OpenAI's prompt cache.  Prefix caching is
# automatic; this key keeps repeated requests from the same session routed
# consistently.
_PROMPT_CACHE_KEY = "open-data-sci-system-v1"

# Entra ID token scope for the Azure OpenAI v1 API.
_ENTRA_TOKEN_SCOPE = "https://ai.azure.com/.default"


def _resolve_v1_base_url(config: OpenDataSciConfig) -> str:
    """Return the Azure OpenAI v1 GA API base URL for the configured resource.

    The v1 API (``{endpoint}/openai/v1/``) is the one Microsoft recommends and
    takes no dated ``api-version``; it is called with the standard OpenAI
    client rather than ``AzureOpenAI``.  Accepts an endpoint given either as
    the bare resource URL or with the ``/openai/v1`` suffix already present.
    """
    if not config.azure_endpoint:
        raise ValueError(
            "Azure OpenAI endpoint is not configured. "
            "Set the AZURE_OPENAI_ENDPOINT environment variable or pass "
            "azure_endpoint in OpenDataSciConfig."
        )
    endpoint = config.azure_endpoint.rstrip("/")
    if not endpoint.endswith("/openai/v1"):
        endpoint += "/openai/v1"
    return endpoint + "/"


def _resolve_credential(config: OpenDataSciConfig) -> SecretStr | Callable[[], str]:
    """Return the API key, or an Entra ID token provider when no key is set.

    Never left as ``None``: ``ChatOpenAI`` would then fall back to
    ``OPENAI_API_KEY`` and send the OpenAI key to the Azure endpoint.
    """
    if config.azure_api_key:
        return config.azure_api_key
    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except ImportError as exc:
        raise ValueError(
            "No Azure OpenAI API key is configured. Set AZURE_OPENAI_API_KEY, or "
            "install azure-identity to authenticate with a service principal "
            "(AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET)."
        ) from exc
    token_provider: Callable[[], str] = get_bearer_token_provider(
        DefaultAzureCredential(), _ENTRA_TOKEN_SCOPE
    )
    return token_provider


def create_azure_model(config: OpenDataSciConfig, *, secondary: bool = False) -> BaseChatModel:
    """Instantiate an Azure OpenAI model (v1 API) with a stable prompt cache key."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ValueError("langchain-openai is not installed.") from exc
    return ChatOpenAI(
        model=config.secondary_model if secondary else config.model,
        base_url=_resolve_v1_base_url(config),
        api_key=_resolve_credential(config),
        max_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        model_kwargs={"prompt_cache_key": _PROMPT_CACHE_KEY},
    )
