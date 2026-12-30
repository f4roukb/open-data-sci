"""Log every request a model API rejects, at ERROR level.

A rejection takes one of two forms:

* **A refusal** — the request succeeds (HTTP 200) but the model declines it.
  Anthropic reports ``stop_reason: "refusal"`` with a ``stop_details`` object
  carrying the ``category`` and ``explanation``; Bedrock Converse reports it
  through ``stopReason``.  Nothing raises, so without this handler a refusal
  would pass silently as an empty or truncated answer.
* **An API error** — the request itself is rejected (400, 401, 403, 404, ...).
  Transient errors (rate limits, overload, connection failures) are left to
  ``factory.with_retry``, which logs each retry as a warning.
"""

import logging
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import ContextOverflowError
from langchain_core.outputs import LLMResult

logger = logging.getLogger(__name__)

# Anthropic Messages API ``stop_reason`` values that mean the model declined.
_ANTHROPIC_REJECTIONS = frozenset({"refusal"})
# Bedrock Converse ``stopReason`` values that mean the request was declined.
_BEDROCK_REJECTIONS = frozenset({"refusal", "content_filtered", "guardrail_intervened"})

# Substrings of an error's type name or message that mark it as transient.
_TRANSIENT_KEYWORDS = frozenset(
    [
        "rate limit",
        "ratelimit",
        "rate_limit",
        "429",
        "too many requests",
        "overloaded",
        "overload",
        "503",
        "service unavailable",
        "throttl",
        "connection error",
        "connection refused",
        "connecterror",
        "apiconnectionerror",
    ]
)


# How servers behind the OpenAI API say that a request is longer than the model's
# context, where LangChain doesn't recognise it.
_OVERFLOW_KEYWORDS = (
    "exceeds the available context size",  # llama.cpp
    "maximum context length",  # vLLM, SGLang
)


def is_context_overflow(exc: BaseException) -> bool:
    """Whether the model rejected a request for being longer than its context."""
    text = str(exc).lower()
    return isinstance(exc, ContextOverflowError) or any(kw in text for kw in _OVERFLOW_KEYWORDS)


# How providers say that a model can't view images.
_IMAGE_REFUSAL_KEYWORDS = (
    "image",  # llama.cpp, Ollama, OpenAI, Bedrock, ...
    "not a multimodal model",  # vLLM
)


def is_image_refusal(exc: BaseException) -> bool:
    """Whether the model rejected a request, which had images, for having them."""
    text = str(exc).lower()
    return any(kw in text for kw in _IMAGE_REFUSAL_KEYWORDS)


def is_transient_error(exc: Exception) -> bool:
    """Return True for errors worth retrying (rate limits, overload, connection failures)."""
    if is_context_overflow(exc):
        return False  # though its token count may contain "429"
    text = (type(exc).__name__ + " " + str(exc)).lower()
    return any(kw in text for kw in _TRANSIENT_KEYWORDS)


class ApiRejectionLogger(BaseCallbackHandler):
    """Callback handler that logs refusals and non-transient API errors."""

    # Logging is cheap and must not be deferred to a thread pool.
    run_inline = True

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        llm_output = response.llm_output or {}
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                metadata = {**llm_output, **(getattr(message, "response_metadata", None) or {})}
                _log_if_refused(metadata)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        # A BaseException (cancellation, Ctrl-C) is an interruption, not a rejection.
        if not isinstance(error, Exception) or is_transient_error(error):
            return
        if is_context_overflow(error):
            return  # the agent compacts its context and tries again
        if is_image_refusal(error):
            return  # the agent tries again without the images
        logger.error("Model API rejected the request: %s: %s", type(error).__name__, error)


def _log_if_refused(metadata: dict[str, Any]) -> None:
    model = metadata.get("model_name") or metadata.get("model") or "unknown model"
    if (reason := metadata.get("stop_reason")) in _ANTHROPIC_REJECTIONS:
        details = metadata.get("stop_details") or {}
        logger.error(
            "Model %s refused the request (stop_reason=%s, category=%s): %s",
            model,
            reason,
            details.get("category"),
            details.get("explanation") or "no explanation provided",
        )
    elif (reason := metadata.get("stopReason")) in _BEDROCK_REJECTIONS:
        logger.error("Model %s refused the request (stopReason=%s)", model, reason)


API_REJECTION_LOGGER = ApiRejectionLogger()
