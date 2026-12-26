from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import (
    OLLAMA_DEFAULT_BASE_URL,
    OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
    SECONDARY_MAX_TOKENS,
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
        api_key=config.openai_api_key or SecretStr("EMPTY"),
        max_tokens=SECONDARY_MAX_TOKENS if secondary else None,
    )
