from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import SECONDARY_MAX_TOKENS

# Where each server listens by default, used when ``llm_server_base_url`` is not set.
_OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434"
_OPENAI_COMPATIBLE_DEFAULT_BASE_URL = "http://localhost:8000/v1"


def create_ollama_model(config: OpenDataSciConfig, *, secondary: bool = False) -> BaseChatModel:
    """Instantiate a ``ChatOllama`` model against a local Ollama server."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise ValueError("langchain-ollama is not installed.") from exc
    model: BaseChatModel = ChatOllama(
        model=config.secondary_model if secondary else config.model,
        base_url=config.llm_server_base_url or _OLLAMA_DEFAULT_BASE_URL,
        num_predict=SECONDARY_MAX_TOKENS if secondary else None,
    )
    return model


def create_openai_compatible_model(
    config: OpenDataSciConfig, *, secondary: bool = False
) -> BaseChatModel:
    """Instantiate a ``ChatOpenAI`` model against any OpenAI-compatible inference server
    (e.g. vLLM, LM Studio, llama.cpp, text-generation-inference, ...)."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ValueError("langchain-openai is not installed.") from exc
    return ChatOpenAI(
        model=config.secondary_model if secondary else config.model,
        base_url=config.llm_server_base_url or _OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
        api_key=config.openai_api_key or SecretStr("EMPTY"),
        max_tokens=SECONDARY_MAX_TOKENS if secondary else None,
    )
