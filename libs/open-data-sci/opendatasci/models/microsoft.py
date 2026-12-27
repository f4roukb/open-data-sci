from typing import Callable

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from opendatasci.entities.providers import SECONDARY_MAX_TOKENS

# Stable routing hint for Azure OpenAI's prompt cache.  Prefix caching is
# automatic; this key keeps repeated requests from the same session routed
# consistently.
_PROMPT_CACHE_KEY = "open-data-sci-system-v1"

# Entra ID token scope for the Azure OpenAI v1 API.
_ENTRA_TOKEN_SCOPE = "https://ai.azure.com/.default"


def _resolve_v1_base_url(azure_endpoint: str | None) -> str:
    """Return the Azure OpenAI v1 GA API base URL for the configured resource.

    The v1 API (``{endpoint}/openai/v1/``) is the one Microsoft recommends and
    takes no dated ``api-version``; it is called with the standard OpenAI
    client rather than ``AzureOpenAI``.  Accepts an endpoint given either as
    the bare resource URL or with the ``/openai/v1`` suffix already present.
    """
    if not azure_endpoint:
        raise ValueError(
            "Azure OpenAI endpoint is not configured. "
            "Set the AZURE_OPENAI_ENDPOINT environment variable or pass "
            "azure_endpoint in OpenDataSciConfig."
        )
    endpoint = azure_endpoint.rstrip("/")
    if not endpoint.endswith("/openai/v1"):
        endpoint += "/openai/v1"
    return endpoint + "/"


def _resolve_credential(azure_api_key: SecretStr | None) -> SecretStr | Callable[[], str]:
    """Return the API key, or an Entra ID token provider when no key is set.

    Never left as ``None``: ``ChatOpenAI`` would then fall back to
    ``OPENAI_API_KEY`` and send the OpenAI key to the Azure endpoint.
    """
    if azure_api_key:
        return azure_api_key
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider

    token_provider: Callable[[], str] = get_bearer_token_provider(
        DefaultAzureCredential(), _ENTRA_TOKEN_SCOPE
    )
    return token_provider


def create_azure_model(
    model: str,
    *,
    azure_api_key: SecretStr | None,
    azure_endpoint: str | None,
    secondary: bool = False,
) -> BaseChatModel:
    """Instantiate an Azure OpenAI model (v1 API) with a stable prompt cache key."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url=_resolve_v1_base_url(azure_endpoint),
        api_key=_resolve_credential(azure_api_key),
        max_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        model_kwargs={"prompt_cache_key": _PROMPT_CACHE_KEY},
    )
