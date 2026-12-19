from langchain_core.language_models import BaseChatModel

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import SECONDARY_MAX_TOKENS

# Stable routing hint passed via OpenAI's `prompt_cache_key`. Caching itself is
# automatic for prompts >= 1024 tokens; this key just ensures repeated requests
# from the same OpenDataSci session land on the same backend, maximising cache hits.
_PROMPT_CACHE_KEY = "open-data-sci-system-v1"


def create_openai_model(config: OpenDataSciConfig, *, secondary: bool = False) -> BaseChatModel:
    """Instantiate a ``ChatOpenAI`` model with a stable prompt cache key."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ValueError("langchain-openai is not installed.") from exc
    return ChatOpenAI(
        model=config.secondary_model if secondary else config.model,
        api_key=config.openai_api_key,
        reasoning_effort="medium",
        max_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        model_kwargs={"prompt_cache_key": _PROMPT_CACHE_KEY},
    )
