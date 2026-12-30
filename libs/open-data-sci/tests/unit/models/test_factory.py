"""Unit tests for opendatasci.models.factory.bind_structured_output."""

from unittest.mock import MagicMock

import pytest
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

from opendatasci.models.factory import bind_structured_output


class _Schema(BaseModel):
    answer: str


class TestBindStructuredOutput:
    def test_anthropic_uses_native_json_schema(self) -> None:
        # Current Claude models reject forced tool_choice, so the forced-tool-call
        # method must not be used for Anthropic models.
        llm = MagicMock(spec=ChatAnthropic)
        bind_structured_output(llm, _Schema)
        llm.with_structured_output.assert_called_once_with(_Schema, method="json_schema")

    def test_bedrock_uses_native_json_schema(self) -> None:
        # langchain-aws ships with the optional ``aws`` extra.
        chat_bedrock_converse = pytest.importorskip("langchain_aws").ChatBedrockConverse
        llm = MagicMock(spec=chat_bedrock_converse)
        bind_structured_output(llm, _Schema)
        llm.with_structured_output.assert_called_once_with(_Schema, method="json_schema")

    def test_other_providers_use_default_method(self) -> None:
        llm = MagicMock()
        bind_structured_output(llm, _Schema, include_raw=True)
        llm.with_structured_output.assert_called_once_with(_Schema, include_raw=True)
