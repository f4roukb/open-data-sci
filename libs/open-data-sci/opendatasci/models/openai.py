from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from opendatasci.entities.providers import SECONDARY_MAX_TOKENS

# Stable routing hint passed via OpenAI's `prompt_cache_key`. Caching itself is
# automatic for prompts >= 1024 tokens; this key just ensures repeated requests
# from the same OpenDataSci session land on the same backend, maximising cache hits.
_PROMPT_CACHE_KEY = "open-data-sci-system-v1"


def create_openai_model(
    model: str,
    *,
    openai_api_key: SecretStr | None,
    secondary: bool = False,
) -> BaseChatModel:
    """Instantiate a ``ChatOpenAI`` model with a stable prompt cache key."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        api_key=openai_api_key,
        reasoning_effort="medium",
        max_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        model_kwargs={"prompt_cache_key": _PROMPT_CACHE_KEY},
    )
