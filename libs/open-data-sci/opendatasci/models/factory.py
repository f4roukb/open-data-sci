"""
LLM provider factory for the Agent.
"""

import asyncio
import logging
import random
from importlib.util import find_spec
from typing import Any

from langchain_core.language_models import BaseChatModel

from opendatasci._utils.import_utils import import_function
from opendatasci._utils.package_extras_utils import install_command
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.internal_calls import INTERNAL_CALL_TAG
from opendatasci.entities.providers import PROVIDER_SPECS, Provider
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


def missing_client_message(provider: Provider) -> str | None:
    """How to install *provider*'s client, or ``None`` when it is there."""
    spec = PROVIDER_SPECS[provider]
    if spec.extra is None or spec.client_module is None or find_spec(spec.client_module):
        return None
    return _install_message(spec.label, spec.client_module, spec.extra)


def _install_message(label: str, module: str | None, extra: str) -> str:
    return f"{label} needs {module!r}. Run: {install_command(extra)}"


def _create(provider: Provider, config: OpenDataSciConfig, *, secondary: bool) -> BaseChatModel:
    spec = PROVIDER_SPECS[provider]
    try:
        llm = import_function(spec.constructor)(
            config.secondary_model if secondary else config.model,
            secondary=secondary,
            **{setting.field: getattr(config, setting.field) for setting in spec.required_fields},
        )
    except ModuleNotFoundError as exc:
        if spec.extra is None:
            raise
        raise ImportError(_install_message(spec.label, exc.name, spec.extra)) from exc
    return _with_rejection_logging(llm)


def create_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate the primary LLM for the agent and workers.

    Refusals and rejected API requests are logged as errors.

    Raises:
        ImportError: If the provider's client isn't installed; it says how to.
    """
    return _create(config.provider, config, secondary=False)


def create_secondary_model(config: OpenDataSciConfig) -> BaseChatModel:
    """Instantiate the secondary (auxiliary) LLM for lightweight tasks such as summarization.

    It may be another provider's than the primary model: each reads its own
    credentials. Refusals and rejected API requests are logged as errors. Its calls
    are tagged as internal, so its output never shows as the agent's.

    Raises:
        ImportError: If the provider's client isn't installed; it says how to.
    """
    llm = _create(config.secondary_provider, config, secondary=True)
    llm.tags = [*(llm.tags or []), INTERNAL_CALL_TAG]
    return llm
