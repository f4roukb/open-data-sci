"""Unit tests for opendatasci.models.anthropic factory functions."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from anthropic.types import RefusalStopDetails
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from opendatasci.configs import OpenDataSciConfig
from opendatasci.models.anthropic import (
    cached_system_prompt,
    create_anthropic_model,
)

_NO_DISPLAY_THINKING = {
    "type": "adaptive",
    "display": "omitted",
    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
}


@pytest.fixture
def fake_chat_anthropic(monkeypatch):
    """Insert a fake ``langchain_anthropic`` module with a recording ``ChatAnthropic``."""
    captured: dict = {}

    def _ctor(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatAnthropic", **kwargs)

    fake_module = MagicMock(name="langchain_anthropic_stub")
    fake_module.ChatAnthropic = _ctor
    monkeypatch.setitem(sys.modules, "langchain_anthropic", fake_module)
    return captured


class TestCreateAnthropicPrimaryModel:
    def test_uses_resolved_model(self, fake_chat_anthropic) -> None:
        config = OpenDataSciConfig(provider="anthropic", model="claude-test-1")  # type: ignore[arg-type]
        create_anthropic_model(config)
        assert fake_chat_anthropic["model"] == "claude-test-1"

    def test_falls_back_to_provider_default_when_model_unset(self, fake_chat_anthropic) -> None:
        config = OpenDataSciConfig(provider="anthropic")  # type: ignore[arg-type]
        create_anthropic_model(config)
        assert fake_chat_anthropic["model"] == config.model

    def test_uses_adaptive_thinking_without_display_or_sampling_params(
        self, fake_chat_anthropic
    ) -> None:
        # Current Claude models reject sampling params and only support adaptive
        # thinking; reasoning text is not needed, so its display is omitted.
        create_anthropic_model(OpenDataSciConfig(provider="anthropic"))  # type: ignore[arg-type]
        assert fake_chat_anthropic["thinking"] == _NO_DISPLAY_THINKING
        assert "temperature" not in fake_chat_anthropic

    def test_api_key_from_config_preferred_over_env(self, fake_chat_anthropic, monkeypatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
        config = OpenDataSciConfig(provider="anthropic", anthropic_api_key="config-key")  # type: ignore[arg-type]
        create_anthropic_model(config)
        assert fake_chat_anthropic["api_key"].get_secret_value() == "config-key"

    def test_api_key_falls_back_to_env_var(self, fake_chat_anthropic, monkeypatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "env-fallback")
        config = OpenDataSciConfig(provider="anthropic")  # type: ignore[arg-type]
        create_anthropic_model(config)
        assert fake_chat_anthropic["api_key"].get_secret_value() == "env-fallback"

    def test_medium_effort_like_every_other_model(self, fake_chat_anthropic) -> None:
        create_anthropic_model(OpenDataSciConfig(provider="anthropic"))  # type: ignore[arg-type]
        assert fake_chat_anthropic["effort"] == "medium"

    def test_max_tokens_set_for_thinking(self, fake_chat_anthropic) -> None:
        create_anthropic_model(OpenDataSciConfig(provider="anthropic"))  # type: ignore[arg-type]
        # Large max_tokens budget gives adaptive thinking room to work.
        assert fake_chat_anthropic["max_tokens"] == 16000


class TestCreateAnthropicSecondaryModel:
    def test_uses_resolved_secondary_model(self, fake_chat_anthropic) -> None:
        config = OpenDataSciConfig(provider="anthropic", secondary_model="haiku-test")  # type: ignore[arg-type]
        create_anthropic_model(config, secondary=True)
        assert fake_chat_anthropic["model"] == "haiku-test"

    def test_no_sampling_params(self, fake_chat_anthropic) -> None:
        create_anthropic_model(OpenDataSciConfig(provider="anthropic"), secondary=True)  # type: ignore[arg-type]
        assert "temperature" not in fake_chat_anthropic

    def test_adaptive_thinking_at_medium_effort(self, fake_chat_anthropic) -> None:
        create_anthropic_model(OpenDataSciConfig(provider="anthropic"), secondary=True)  # type: ignore[arg-type]
        assert fake_chat_anthropic["thinking"] == _NO_DISPLAY_THINKING
        assert fake_chat_anthropic["effort"] == "medium"

    def test_max_tokens_leaves_room_for_thinking(self, fake_chat_anthropic) -> None:
        create_anthropic_model(OpenDataSciConfig(provider="anthropic"), secondary=True)  # type: ignore[arg-type]
        assert fake_chat_anthropic["max_tokens"] == 4000


class TestClaude56Requests:
    """What the real langchain-anthropic sends for the 5.6 models."""

    @pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
    def test_edited_history_drops_thinking_rather_than_failing(self, model: str) -> None:
        # The history the agent sends changes (modes, summaries, compaction), which
        # these models reject with a 400 unless asked to drop the thinking after it.
        llm = create_anthropic_model(
            OpenDataSciConfig(provider="anthropic", model=model, anthropic_api_key="k")  # type: ignore[arg-type]
        )
        payload = llm._get_request_payload([HumanMessage("hi")])  # type: ignore[attr-defined]
        assert payload["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
        assert "thinking-binding-controls-2026-08-01" in payload["betas"]

    @pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
    def test_a_compacted_turn_can_be_sent(self, model: str) -> None:
        # AgentLoopCompactor puts a system message in the middle of the turn.
        llm = create_anthropic_model(
            OpenDataSciConfig(provider="anthropic", model=model, anthropic_api_key="k")  # type: ignore[arg-type]
        )
        payload = llm._get_request_payload(  # type: ignore[attr-defined]
            [SystemMessage("base"), HumanMessage("q"), SystemMessage("compacted"), AIMessage("a")]
        )
        assert [m["role"] for m in payload["messages"]] == ["user", "system", "assistant"]


class TestCachedSystemPrompt:
    def test_wraps_in_ephemeral_cache_breakpoint(self) -> None:
        # Anthropic uses explicit cache_control breakpoints rather than automatic caching.
        assert cached_system_prompt("hello") == [
            {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
        ]


class TestStreamedStopDetails:
    """Refusal logging (``models._rejections``) reads ``stop_details`` from the
    response metadata.  langchain-anthropic keeps it on streamed responses
    since 1.9; this runs the real library so an upgrade that drops it fails
    here instead of silently losing refusal categories."""

    def _chunk_for(self, delta: SimpleNamespace):
        model = ChatAnthropic(model="claude-sonnet-5-5", api_key="k")  # type: ignore[call-arg]
        event = SimpleNamespace(type="message_delta", delta=delta, usage=None)
        with patch("langchain_anthropic.chat_models._create_usage_metadata", return_value=None):
            chunk, _ = model._make_message_chunk_from_anthropic_event(
                event, stream_usage=False, coerce_content_to_string=False
            )
        return chunk

    def test_refusal_stop_details_kept(self) -> None:
        details = RefusalStopDetails(type="refusal", category="cyber", explanation="Declined.")
        delta = MagicMock(stop_reason="refusal", stop_sequence=None)
        delta.model_dump.return_value = {
            "stop_reason": "refusal",
            "stop_details": details.model_dump(),
        }
        chunk = self._chunk_for(delta)
        assert chunk.response_metadata["stop_reason"] == "refusal"
        assert chunk.response_metadata["stop_details"] == {
            "type": "refusal",
            "category": "cyber",
            "explanation": "Declined.",
        }
