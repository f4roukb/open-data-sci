"""
LLM provider factory for the Agent.
"""

import asyncio
import logging
import random
from typing import Any

from langchain_core.language_models import BaseChatModel

from opendatasci._utils.import_utils import import_function
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS
from opendatasci.models._rejections import API_REJECTION_LOGGER, is_transient_error

_LOG = logging.getLogger(__name__)

_MAX_RETRY_WAIT = 60.0
_DEFAULT_MAX_ATTEMPTS = 5


class RetryRunnable:
    """Wraps a LangChain Runnable, retrying transient errors with exponential backoff."""

    def __init__(self, runnable: Any, max_attempts: int = _DEFAULT_MAX_ATTEMPTS) -> None:
        self._runnable = runnable
        self._max_attempts = max_attempts

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        for attempt in range(self._max_attempts):
            try:
                return await self._runnable.ainvoke(*args, **kwargs)
            except Exception as exc:
                if is_transient_error(exc) and attempt < self._max_attempts - 1:
                    wait = min(_MAX_RETRY_WAIT, (2**attempt) + random.random())
                    _LOG.warning(
                        "LLM transient error (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1,
                        self._max_attempts,
                        wait,
                        exc,
                    )
                    await asyncio.sleep(wait)
                else:
                    raise


def with_retry(runnable: Any, max_attempts: int = _DEFAULT_MAX_ATTEMPTS) -> RetryRunnable:
    """Wrap *runnable* so that transient LLM errors are retried with exponential backoff."""
    return RetryRunnable(runnable, max_attempts=max_attempts)


def bind_structured_output(llm: BaseChatModel, schema: type[Any], **kwargs: Any) -> Any:
    """Bind *schema* as *llm*'s structured-output parser.

    Claude models (Anthropic and Bedrock) use ``method="json_schema"`` to get
    native constrained-decoding structured output (``output_config.format`` /
    Bedrock's ``outputConfig.textFormat``), which guarantees schema-conformant
    JSON.  The forced-tool-call method every other provider uses is not an
    option there: current Claude models reject forced ``tool_choice``.
    """
    from opendatasci.models.aws import is_bedrock_model

    if is_bedrock_model(llm) or _is_anthropic_model(llm):
        return llm.with_structured_output(schema, method="json_schema", **kwargs)
    return llm.with_structured_output(schema, **kwargs)


def _is_anthropic_model(llm: Any) -> bool:
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError:
        return False
    return isinstance(llm, ChatAnthropic)


def _with_rejection_logging(llm: BaseChatModel) -> BaseChatModel:
    """Attach the handler that logs refusals and rejected API requests as errors."""
    llm.callbacks = [*(llm.callbacks or []), API_REJECTION_LOGGER]  # type: ignore[misc]
    return llm


def create_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate the primary LLM for the agent and workers.

    Refusals and rejected API requests are logged as errors.
    """
    constructor = import_function(PROVIDER_SPECS[config.provider].constructor)
    return _with_rejection_logging(constructor(config))


def create_secondary_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate the secondary (auxiliary) LLM for lightweight tasks such as summarization.

    It may be another provider's than the primary model: each reads its own
    credentials. Refusals and rejected API requests are logged as errors.
    """
    constructor = import_function(PROVIDER_SPECS[config.secondary_provider].constructor)
    return _with_rejection_logging(constructor(config, secondary=True))
