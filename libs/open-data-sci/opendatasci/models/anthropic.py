from typing import Any

from langchain_core.language_models import BaseChatModel

from opendatasci.configs import OpenDataSciConfig

# Only Claude 5.5-generation models (Opus / Sonnet / Haiku 5.5, Fable 5.2) are
# supported.  All of them share the same request surface:
#   * adaptive thinking is the only thinking mode (budget_tokens -> 400, and
#     ``{"type": "disabled"}`` -> 400 on Opus / Sonnet 5.5);
#   * sampling parameters (temperature / top_p / top_k) are rejected -> 400;
#   * forced ``tool_choice`` (``any`` / ``tool``) is rejected -> 400, so
#     structured output uses native JSON-schema output (see
#     ``factory.bind_structured_output``).
# Reasoning text is not needed downstream, so the API is asked to omit it:
# thinking blocks come back with an empty ``thinking`` field (plus the
# signature that must be passed back), and no summary is generated.
ADAPTIVE_THINKING_NO_DISPLAY = {"type": "adaptive", "display": "omitted"}


def create_anthropic_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a ``ChatAnthropic`` model with adaptive thinking."""
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:
        raise ValueError("langchain-anthropic is not installed.") from exc
    return ChatAnthropic(
        model=config.model,
        api_key=config.anthropic_api_key,
        max_tokens=16000,
        thinking=ADAPTIVE_THINKING_NO_DISPLAY,
    )


def create_anthropic_secondary_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a cheap ``ChatAnthropic`` model for auxiliary tasks.

    Thinking cannot be turned off on current Claude models, so the secondary
    model runs adaptive thinking at ``low`` effort: the model skips thinking on
    most simple requests and keeps it short otherwise.  ``max_tokens`` leaves
    headroom for that thinking on top of the short auxiliary answer.
    """
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:
        raise ValueError("langchain-anthropic is not installed.") from exc
    return ChatAnthropic(
        model=config.secondary_model,
        api_key=config.anthropic_api_key,
        max_tokens=4000,
        thinking=ADAPTIVE_THINKING_NO_DISPLAY,
        effort="low",
    )


def cached_system_prompt(prompt: str) -> list[dict[str, Any]]:
    """Wrap *prompt* with Anthropic's ephemeral cache breakpoint."""
    return [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]
