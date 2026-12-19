"""Unit tests for opendatasci.models.openai factory functions."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import SECONDARY_MAX_TOKENS
from opendatasci.models.openai import (
    _PROMPT_CACHE_KEY,
    create_openai_model,
)


@pytest.fixture
def fake_chat_openai(monkeypatch):
    """Insert a fake ``langchain_openai`` module with a recording ``ChatOpenAI``."""
    captured: dict = {}

    def _ctor(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatOpenAI", **kwargs)

    fake_module = MagicMock(name="langchain_openai_stub")
    fake_module.ChatOpenAI = _ctor
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    return captured


class TestCreateOpenAIPrimaryModel:
    def test_uses_resolved_model(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="openai", model="gpt-test")  # type: ignore[arg-type]
        create_openai_model(config)
        assert fake_chat_openai["model"] == "gpt-test"

    def test_falls_back_to_provider_default_when_model_unset(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="openai")  # type: ignore[arg-type]
        create_openai_model(config)
        assert fake_chat_openai["model"] == config.model

    def test_temperature_not_sent(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="openai")  # type: ignore[arg-type]
        create_openai_model(config)
        assert "temperature" not in fake_chat_openai

    def test_reasoning_effort_set_to_medium(self, fake_chat_openai) -> None:
        create_openai_model(OpenDataSciConfig(provider="openai"))  # type: ignore[arg-type]
        assert fake_chat_openai["reasoning_effort"] == "medium"

    def test_prompt_cache_key_forwarded_via_model_kwargs(self, fake_chat_openai) -> None:
        # A stable prompt_cache_key is needed so repeated calls route to the same backend.
        create_openai_model(OpenDataSciConfig(provider="openai"))  # type: ignore[arg-type]
        assert fake_chat_openai["model_kwargs"] == {"prompt_cache_key": _PROMPT_CACHE_KEY}

    def test_api_key_from_config_preferred_over_env(self, fake_chat_openai, monkeypatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        config = OpenDataSciConfig(provider="openai", openai_api_key="config-key")  # type: ignore[arg-type]
        create_openai_model(config)
        assert fake_chat_openai["api_key"].get_secret_value() == "config-key"

    def test_api_key_falls_back_to_env_var(self, fake_chat_openai, monkeypatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "env-fallback")
        config = OpenDataSciConfig(provider="openai")  # type: ignore[arg-type]
        create_openai_model(config)
        assert fake_chat_openai["api_key"].get_secret_value() == "env-fallback"

    def test_missing_package_raises_llm_provider_error(self, monkeypatch) -> None:
        monkeypatch.delitem(sys.modules, "langchain_openai", raising=False)
        with patch.dict(sys.modules, {"langchain_openai": None}):
            with pytest.raises(ValueError, match="langchain-openai"):
                create_openai_model(OpenDataSciConfig(provider="openai"))  # type: ignore[arg-type]


class TestCreateOpenAISecondaryModel:
    def test_uses_resolved_secondary_model(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="openai", secondary_model="gpt-mini-test")  # type: ignore[arg-type]
        create_openai_model(config, secondary=True)
        assert fake_chat_openai["model"] == "gpt-mini-test"

    def test_temperature_not_sent(self, fake_chat_openai) -> None:
        create_openai_model(OpenDataSciConfig(provider="openai"), secondary=True)  # type: ignore[arg-type]
        assert "temperature" not in fake_chat_openai

    def test_max_tokens_is_capped_low(self, fake_chat_openai) -> None:
        create_openai_model(OpenDataSciConfig(provider="openai"), secondary=True)  # type: ignore[arg-type]
        assert fake_chat_openai["max_tokens"] == SECONDARY_MAX_TOKENS

    def test_reasons_at_medium_effort_like_the_primary_model(self, fake_chat_openai) -> None:
        create_openai_model(OpenDataSciConfig(provider="openai"), secondary=True)  # type: ignore[arg-type]
        assert fake_chat_openai["reasoning_effort"] == "medium"

    def test_prompt_cache_key_also_set_on_secondary_model(self, fake_chat_openai) -> None:
        create_openai_model(OpenDataSciConfig(provider="openai"), secondary=True)  # type: ignore[arg-type]
        assert fake_chat_openai["model_kwargs"] == {"prompt_cache_key": _PROMPT_CACHE_KEY}

    def test_missing_package_raises_llm_provider_error(self, monkeypatch) -> None:
        monkeypatch.delitem(sys.modules, "langchain_openai", raising=False)
        with patch.dict(sys.modules, {"langchain_openai": None}):
            with pytest.raises(ValueError, match="langchain-openai"):
                create_openai_model(OpenDataSciConfig(provider="openai"), secondary=True)  # type: ignore[arg-type]
