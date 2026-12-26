from collections.abc import Mapping

import httpx
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import (
    OLLAMA_DEFAULT_BASE_URL,
    OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
    SECONDARY_MAX_TOKENS,
    ModelListUnavailableError,
)


def create_ollama_model(config: OpenDataSciConfig, *, secondary: bool = False) -> BaseChatModel:
    """Instantiate a ``ChatOllama`` model against a local Ollama server."""
    from langchain_ollama import ChatOllama

    model: BaseChatModel = ChatOllama(
        model=config.secondary_model if secondary else config.model,
        base_url=config.llm_server_base_url or OLLAMA_DEFAULT_BASE_URL,
        num_predict=SECONDARY_MAX_TOKENS if secondary else None,
    )
    return model


def create_openai_compatible_model(
    config: OpenDataSciConfig, *, secondary: bool = False
) -> BaseChatModel:
    """Instantiate a ``ChatOpenAI`` model against any OpenAI-compatible inference server
    (e.g. vLLM, LM Studio, llama.cpp, text-generation-inference, ...)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=config.secondary_model if secondary else config.model,
        base_url=config.llm_server_base_url or OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
        # Servers started without a key accept any.
        api_key=config.llm_server_api_key or SecretStr("EMPTY"),
        max_tokens=SECONDARY_MAX_TOKENS if secondary else None,
    )


_LIST_TIMEOUT_SECONDS = 3.0


def list_openai_compatible_models(settings: Mapping[str, str]) -> list[str]:
    """The models an OpenAI-compatible server serves, from its ``/models`` endpoint.

    *settings* holds ``llm_server_base_url`` and ``llm_server_api_key``, either
    possibly empty.

    Raises:
        ModelListUnavailableError: The server can't be reached or doesn't answer in
            the OpenAI format; the message says which, for the user.
    """
    base_url = settings.get("llm_server_base_url") or OPENAI_COMPATIBLE_DEFAULT_BASE_URL
    api_key = settings.get("llm_server_api_key")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        response = httpx.get(
            f"{base_url.rstrip('/')}/models", headers=headers, timeout=_LIST_TIMEOUT_SECONDS
        )
    except httpx.TimeoutException as exc:
        raise ModelListUnavailableError(
            f"{base_url} didn't answer within {_LIST_TIMEOUT_SECONDS:g} seconds"
        ) from exc
    except httpx.HTTPError as exc:
        raise ModelListUnavailableError(f"Nothing answers at {base_url}") from exc
    if response.status_code in (401, 403):
        raise ModelListUnavailableError(f"{base_url} refused the API key")
    if response.is_error:
        raise ModelListUnavailableError(f"{base_url} answered {response.status_code}")
    try:
        return sorted({str(model["id"]) for model in response.json()["data"]})
    except (ValueError, KeyError, TypeError) as exc:
        raise ModelListUnavailableError(f"{base_url} didn't answer with a model list") from exc
