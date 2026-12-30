"""Unit tests for opendatasci.models._rejections (API rejection logging)."""

import asyncio
import logging

import anthropic
import httpx
import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from opendatasci.configs import OpenDataSciConfig
from opendatasci.models import factory
from opendatasci.models._rejections import API_REJECTION_LOGGER, ApiRejectionLogger

_LOGGER = "opendatasci.models._rejections"


def _result(response_metadata: dict, llm_output: dict | None = None) -> LLMResult:
    message = AIMessage(content="", response_metadata=response_metadata)
    return LLMResult(generations=[[ChatGeneration(message=message)]], llm_output=llm_output)


def _api_error(cls: type[anthropic.APIStatusError], status: int) -> Exception:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)
    return cls("bad request body", response=response, body=None)


@pytest.fixture
def handler() -> ApiRejectionLogger:
    return ApiRejectionLogger()


class TestRefusalLogging:
    def test_anthropic_refusal_logged_with_category_and_explanation(self, handler, caplog) -> None:
        metadata = {
            "model_name": "claude-sonnet-5-5",
            "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "cyber", "explanation": "Declined."},
        }
        with caplog.at_level(logging.ERROR, logger=_LOGGER):
            handler.on_llm_end(_result(metadata))
        [record] = caplog.records
        assert record.levelno == logging.ERROR
        assert "claude-sonnet-5-5" in record.message
        assert "category=cyber" in record.message
        assert "Declined." in record.message

    def test_refusal_from_non_streaming_llm_output(self, handler, caplog) -> None:
        llm_output = {"model": "claude-haiku-5-5", "stop_reason": "refusal", "stop_details": None}
        with caplog.at_level(logging.ERROR, logger=_LOGGER):
            handler.on_llm_end(_result({}, llm_output))
        [record] = caplog.records
        assert "claude-haiku-5-5" in record.message
        assert "no explanation provided" in record.message

    @pytest.mark.parametrize("reason", ["refusal", "content_filtered", "guardrail_intervened"])
    def test_bedrock_stop_reason_logged(self, handler, caplog, reason) -> None:
        with caplog.at_level(logging.ERROR, logger=_LOGGER):
            handler.on_llm_end(_result({"stopReason": reason}))
        [record] = caplog.records
        assert f"stopReason={reason}" in record.message

    @pytest.mark.parametrize(
        "metadata",
        [
            {"stop_reason": "end_turn"},
            {"stop_reason": "max_tokens"},
            {"stopReason": "end_turn"},
            {},
        ],
    )
    def test_normal_completion_not_logged(self, handler, caplog, metadata) -> None:
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            handler.on_llm_end(_result(metadata))
        assert caplog.records == []


class TestErrorLogging:
    @pytest.mark.parametrize(
        ("cls", "status"),
        [
            (anthropic.BadRequestError, 400),
            (anthropic.AuthenticationError, 401),
            (anthropic.PermissionDeniedError, 403),
            (anthropic.NotFoundError, 404),
        ],
    )
    def test_non_transient_error_logged(self, handler, caplog, cls, status) -> None:
        with caplog.at_level(logging.ERROR, logger=_LOGGER):
            handler.on_llm_error(_api_error(cls, status))
        [record] = caplog.records
        assert record.levelno == logging.ERROR
        assert cls.__name__ in record.message

    def test_transient_error_left_to_retry_wrapper(self, handler, caplog) -> None:
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            handler.on_llm_error(_api_error(anthropic.RateLimitError, 429))
        assert caplog.records == []

    def test_image_refusal_left_to_the_agent(self, handler, caplog) -> None:
        with caplog.at_level(logging.ERROR):
            handler.on_llm_error(RuntimeError("image input is not supported"))
        assert not caplog.records

    def test_context_overflow_left_to_the_agent(self, handler, caplog) -> None:
        with caplog.at_level(logging.ERROR):
            handler.on_llm_error(RuntimeError("exceeds the available context size"))
        assert not caplog.records

    def test_cancellation_not_logged(self, handler, caplog) -> None:
        with caplog.at_level(logging.DEBUG, logger=_LOGGER):
            handler.on_llm_error(asyncio.CancelledError())
            handler.on_llm_error(KeyboardInterrupt())
        assert caplog.records == []


class TestAttachedToFactoryModels:
    def test_logger_attached_without_dropping_existing_callbacks(self) -> None:
        existing = ApiRejectionLogger()
        llm = FakeListChatModel(responses=["ok"], callbacks=[existing])
        factory._with_rejection_logging(llm)
        assert llm.callbacks == [existing, API_REJECTION_LOGGER]

    @pytest.mark.parametrize("create", [factory.create_model, factory.create_secondary_model])
    def test_factory_models_carry_the_logger(self, create) -> None:
        config = OpenDataSciConfig(
            provider="openai", secondary_provider="openai", openai_api_key="sk-test"
        )  # type: ignore[arg-type]
        assert API_REJECTION_LOGGER in create(config).callbacks

    def test_refusal_logged_end_to_end(self, caplog) -> None:
        class _Refusing(FakeListChatModel):
            def _generate(self, *args, **kwargs):
                result = super()._generate(*args, **kwargs)
                result.generations[0].message.response_metadata["stop_reason"] = "refusal"
                return result

        llm = factory._with_rejection_logging(_Refusing(responses=[""]))
        with caplog.at_level(logging.ERROR, logger=_LOGGER):
            llm.invoke("hi")
        assert any("refused the request" in r.message for r in caplog.records)
