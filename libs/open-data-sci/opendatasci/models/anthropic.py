from typing import Any

from langchain_core.language_models import BaseChatModel

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import SECONDARY_MAX_TOKENS

# Only Claude 5.5 and 5.6 models (Opus / Sonnet 5.6, Opus / Sonnet / Haiku 5.5)
# and Fable 5.2 are supported.  All of them share the same request surface:
#   * adaptive thinking is the only thinking mode (budget_tokens -> 400, and
#     ``{"type": "disabled"}`` -> 400 on Opus / Sonnet);
#   * sampling parameters (temperature / top_p / top_k) are rejected -> 400;
#   * forced ``tool_choice`` (``any`` / ``tool``) is rejected -> 400, so
#     structured output uses native JSON-schema output (see
#     ``factory.bind_structured_output``).
# Reasoning text is not needed downstream, so the API is asked to omit it:
# thinking blocks come back with an empty ``thinking`` field (plus the
# signature that must be passed back), and no summary is generated.
#
# A thinking block is only valid after the exact system prompt, tools and messages
# it was produced from, and the agent changes those: switching mode, compacting a
# turn, updating the plan.  The 5.6 models reject such a request (400) unless
# asked, with this beta, to drop the blocks that no longer apply.
ADAPTIVE_THINKING_NO_DISPLAY = {
    "type": "adaptive",
    "display": "omitted",
    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
}
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"


def create_anthropic_model(config: OpenDataSciConfig, *, secondary: bool = False) -> BaseChatModel:
    """Instantiate a ``ChatAnthropic`` model with adaptive thinking at ``medium`` effort.

    The *secondary* model too: thinking can't be turned off on current Claude models.
    """
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=config.secondary_model if secondary else config.model,
        api_key=config.anthropic_api_key,
        max_tokens=SECONDARY_MAX_TOKENS if secondary else 16000,
        thinking=ADAPTIVE_THINKING_NO_DISPLAY,
        betas=[THINKING_BINDING_BETA],
        effort="medium",
    )


def cached_system_prompt(prompt: str) -> list[dict[str, Any]]:
    """Wrap *prompt* with Anthropic's ephemeral cache breakpoint."""
    return [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]
