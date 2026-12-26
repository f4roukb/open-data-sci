from typing import Any

from opendatasci._utils.import_utils import import_function
from opendatasci.entities.providers import PROVIDER_SPECS, Provider


def cached_system_prompt(prompt: str, provider: Provider) -> str | list[dict[str, Any]]:
    """Format *prompt* as ``SystemMessage`` content with provider-specific caching.

    Anthropic and Bedrock need an explicit cache breakpoint in the message. The
    others cache the prompt's prefix by themselves, so it stays a plain string:
    OpenAI and Azure OpenAI from 1024 tokens (a stable ``prompt_cache_key``, set
    when the model is created, keeps requests on the same backend), Gemini above
    the model's minimum, and Ollama and OpenAI-compatible servers in the server
    (vLLM with ``--enable-prefix-caching``).
    """
    cacher = PROVIDER_SPECS[provider].prompt_cacher
    content: str | list[dict[str, Any]] = import_function(cacher)(prompt) if cacher else prompt
    return content
