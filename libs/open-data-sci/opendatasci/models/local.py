from langchain_core.language_models import BaseChatModel

from opendatasci.configs import OpenDataSciConfig

# Where each server listens by default, used when ``LLM_SERVER_BASE_URL`` is not set.
_OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434"
_OPENAI_COMPATIBLE_DEFAULT_BASE_URL = "http://localhost:8000/v1"


def create_ollama_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a ``ChatOllama`` model against a local Ollama server."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise ValueError(
            "langchain-ollama is not installed. Run: pip install 'open-data-sci[ollama]'"
        ) from exc
    model: BaseChatModel = ChatOllama(
        model=config.model,
        base_url=config.llm_server_base_url or _OLLAMA_DEFAULT_BASE_URL,
    )
    return model


def create_ollama_secondary_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a cheap ``ChatOllama`` model for auxiliary tasks."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise ValueError(
            "langchain-ollama is not installed. Run: pip install 'open-data-sci[ollama]'"
        ) from exc
    model: BaseChatModel = ChatOllama(
        model=config.secondary_model,
        base_url=config.llm_server_base_url or _OLLAMA_DEFAULT_BASE_URL,
        num_predict=1000,
    )
    return model


def create_openai_compatible_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a ``ChatOpenAI`` model against any OpenAI-compatible inference server
    (e.g. vLLM, LM Studio, llama.cpp, text-generation-inference, ...)."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ValueError("langchain-openai is not installed.") from exc
    return ChatOpenAI(
        model=config.model,
        base_url=config.llm_server_base_url or _OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
        api_key=config.openai_api_key or "EMPTY",
    )


def create_openai_compatible_secondary_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a cheap ``ChatOpenAI`` model for auxiliary tasks against any
    OpenAI-compatible inference server."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ValueError("langchain-openai is not installed.") from exc
    return ChatOpenAI(
        model=config.secondary_model,
        base_url=config.llm_server_base_url or _OPENAI_COMPATIBLE_DEFAULT_BASE_URL,
        api_key=config.openai_api_key or "EMPTY",
        max_tokens=1000,
    )


def cached_system_prompt(prompt: str) -> str:
    """Return the system prompt unchanged.

    Both Ollama and OpenAI-compatible servers (e.g. vLLM) perform automatic
    prefix caching server-side: Ollama enables it by default for recent
    versions, and vLLM enables it when started with `--enable-prefix-caching`.
    Caching is keyed on the leading prompt prefix, so no client-side cache
    markers are required.
    """
    return prompt
