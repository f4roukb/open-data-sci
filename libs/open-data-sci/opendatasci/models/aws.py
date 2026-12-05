from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from opendatasci.configs import OpenDataSciConfig
from opendatasci.models.anthropic import ADAPTIVE_THINKING_NO_DISPLAY

_BedrockBase: type[BaseChatModel] | None
try:
    from langchain_aws import ChatBedrockConverse
except ImportError:
    _BedrockBase = None
else:
    _BedrockBase = ChatBedrockConverse


def _strip_list_usage_fields(chunk: ChatGenerationChunk) -> ChatGenerationChunk:
    """Remove list-valued fields from a chunk's usage_metadata.

    Bedrock's TokenUsage includes a ``cacheDetails`` field (type: list) which
    langchain_core's ``_dict_int_op`` cannot combine — it only accepts int/dict
    values.  Stripping the field here prevents the ValueError that would
    otherwise surface as a spurious error event at the end of each streamed
    response when prompt caching is active.
    """
    msg = chunk.message
    if not (isinstance(msg, AIMessageChunk) and msg.usage_metadata):
        return chunk
    if not any(isinstance(v, list) for v in msg.usage_metadata.values()):
        return chunk
    cleaned = {k: v for k, v in msg.usage_metadata.items() if not isinstance(v, list)}
    return ChatGenerationChunk(
        message=msg.model_copy(update={"usage_metadata": cleaned}),
        generation_info=chunk.generation_info,
    )


if _BedrockBase is not None:

    class _CustomBedrockConverse(_BedrockBase):  # type: ignore[valid-type,misc]
        def _stream(
            self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
        ) -> Any:
            for chunk in super()._stream(messages, stop, run_manager, **kwargs):
                yield _strip_list_usage_fields(chunk)
else:
    _CustomBedrockConverse = None  # type: ignore[assignment,misc]


def create_bedrock_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a Bedrock Converse model with adaptive thinking and streaming enabled."""
    if _CustomBedrockConverse is None:
        raise ValueError("langchain-aws is not installed.")
    return _CustomBedrockConverse(
        model=config.model,
        region_name=config.aws_region,
        max_tokens=16000,
        additional_model_request_fields={
            "thinking": ADAPTIVE_THINKING_NO_DISPLAY,
            "output_config": {"effort": "medium"},
        },
        # langchain-aws's set_disable_streaming validator only recognises
        # "claude-3" model IDs as streaming-capable, so current Claude IDs
        # default to disable_streaming=True and every response would arrive as
        # a single non-streamed chunk.  They support ConverseStream with tools,
        # so override the auto-detection explicitly.
        disable_streaming=False,
    )


def is_bedrock_model(llm: Any) -> bool:
    """Return True if *llm* is a Bedrock Converse chat model instance."""
    return _BedrockBase is not None and isinstance(llm, _BedrockBase)


def create_bedrock_secondary_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate a cheap Bedrock model for auxiliary tasks.

    Thinking cannot be turned off on current Claude models, so the secondary
    model runs adaptive thinking at ``low`` effort, with ``max_tokens`` leaving
    headroom for it on top of the short auxiliary answer.
    """
    if _BedrockBase is None:
        raise ValueError("langchain-aws is not installed.")
    return _BedrockBase(
        model=config.secondary_model,
        region_name=config.aws_region,
        max_tokens=4000,
        # langchain-aws only streams model IDs it recognises; Claude 5.5
        # supports streaming, so opt in explicitly (as the primary does).
        disable_streaming=False,
        additional_model_request_fields={
            "thinking": ADAPTIVE_THINKING_NO_DISPLAY,
            "output_config": {"effort": "low"},
        },
    )


def cached_system_prompt(prompt: str) -> list[dict[str, Any]]:
    """Wrap *prompt* with a Bedrock Converse cache point breakpoint."""
    return [{"type": "text", "text": prompt}, {"cachePoint": {"type": "default"}}]
