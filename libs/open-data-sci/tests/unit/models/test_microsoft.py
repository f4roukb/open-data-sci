"""Unit tests for opendatasci.models.microsoft factory functions."""

import sys
from unittest.mock import MagicMock, patch

import pytest

from opendatasci.configs import OpenDataSciConfig
from opendatasci.models.microsoft import (
    _ENTRA_TOKEN_SCOPE,
    _PROMPT_CACHE_KEY,
    cached_system_prompt,
    create_azure_model,
    create_azure_secondary_model,
)

_ENDPOINT = "https://my-resource.openai.azure.com"
_V1_BASE_URL = "https://my-resource.openai.azure.com/openai/v1/"


@pytest.fixture
def fake_chat_openai(monkeypatch):
    """Insert a fake ``langchain_openai`` module with a recording ``ChatOpenAI``.

    An API key is set by default so the tests don't fall through to Entra ID auth.
    """
    captured: dict = {}

    def _ctor(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatOpenAI", **kwargs)

    fake_module = MagicMock(name="langchain_openai_stub")
    fake_module.ChatOpenAI = _ctor
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    return captured


class TestCreateAzurePrimaryModel:
    def test_uses_resolved_model(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(
            provider="azure", model="gpt-6.2-sol-test", azure_endpoint=_ENDPOINT
        )  # type: ignore[arg-type]
        create_azure_model(config)
        assert fake_chat_openai["model"] == "gpt-6.2-sol-test"

    def test_falls_back_to_provider_default(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
        create_azure_model(config)
        assert fake_chat_openai["model"] == config.model

    @pytest.mark.parametrize(
        "endpoint",
        [
            _ENDPOINT,
            _ENDPOINT + "/",
            _ENDPOINT + "/openai/v1",
            _ENDPOINT + "/openai/v1/",
        ],
    )
    def test_targets_v1_api(self, fake_chat_openai, endpoint) -> None:
        # The v1 GA API takes no dated api-version; the resource endpoint is
        # normalised to its /openai/v1/ base URL whichever form it is given in.
        config = OpenDataSciConfig(provider="azure", azure_endpoint=endpoint)  # type: ignore[arg-type]
        create_azure_model(config)
        assert fake_chat_openai["base_url"] == _V1_BASE_URL
        assert "api_version" not in fake_chat_openai

    def test_endpoint_from_env_var(self, fake_chat_openai, monkeypatch) -> None:
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", _ENDPOINT)
        config = OpenDataSciConfig(provider="azure")  # type: ignore[arg-type]
        create_azure_model(config)
        assert fake_chat_openai["base_url"] == _V1_BASE_URL

    def test_missing_endpoint_raises_llm_provider_error(
        self, fake_chat_openai, monkeypatch
    ) -> None:
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        config = OpenDataSciConfig(provider="azure")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
            create_azure_model(config)

    def test_api_key_from_config_preferred_over_env(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(
            provider="azure", azure_endpoint=_ENDPOINT, azure_api_key="config-key"
        )  # type: ignore[arg-type]
        create_azure_model(config)
        assert fake_chat_openai["api_key"] == "config-key"

    def test_api_key_falls_back_to_env_var(self, fake_chat_openai, monkeypatch) -> None:
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "env-fallback")
        config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
        create_azure_model(config)
        assert fake_chat_openai["api_key"] == "env-fallback"

    def test_temperature_not_sent(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
        create_azure_model(config)
        assert "temperature" not in fake_chat_openai

    def test_prompt_cache_key_forwarded(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
        create_azure_model(config)
        assert fake_chat_openai["model_kwargs"] == {"prompt_cache_key": _PROMPT_CACHE_KEY}


class TestAzureEntraIdAuth:
    """Without an API key, a service principal (Entra ID) token provider is used."""

    def test_token_provider_used_when_no_api_key(self, fake_chat_openai, monkeypatch) -> None:
        monkeypatch.delenv("AZURE_OPENAI_API_KEY")
        token_provider = MagicMock(name="token_provider")
        fake_identity = MagicMock(name="azure_identity_stub")
        fake_identity.get_bearer_token_provider.return_value = token_provider
        with patch.dict(sys.modules, {"azure.identity": fake_identity}):
            config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
            create_azure_model(config)
        assert fake_chat_openai["api_key"] is token_provider
        fake_identity.get_bearer_token_provider.assert_called_once_with(
            fake_identity.DefaultAzureCredential.return_value, _ENTRA_TOKEN_SCOPE
        )

    def test_missing_key_and_identity_raises(self, fake_chat_openai, monkeypatch) -> None:
        # Must never fall back to OPENAI_API_KEY and send it to the Azure endpoint.
        monkeypatch.delenv("AZURE_OPENAI_API_KEY")
        monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
        with patch.dict(sys.modules, {"azure.identity": None}):
            config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="AZURE_OPENAI_API_KEY"):
                create_azure_model(config)
        assert fake_chat_openai == {}


class TestCreateAzureSecondaryModel:
    def test_uses_resolved_secondary_model(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(
            provider="azure", secondary_model="gpt-6-luna-test", azure_endpoint=_ENDPOINT
        )  # type: ignore[arg-type]
        create_azure_secondary_model(config)
        assert fake_chat_openai["model"] == "gpt-6-luna-test"
        assert fake_chat_openai["base_url"] == _V1_BASE_URL

    def test_missing_endpoint_raises_llm_provider_error(
        self, fake_chat_openai, monkeypatch
    ) -> None:
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        config = OpenDataSciConfig(provider="azure")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="AZURE_OPENAI_ENDPOINT"):
            create_azure_secondary_model(config)

    def test_temperature_not_sent(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
        create_azure_secondary_model(config)
        assert "temperature" not in fake_chat_openai

    def test_max_tokens_capped(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
        create_azure_secondary_model(config)
        assert fake_chat_openai["max_tokens"] == 1000

    def test_prompt_cache_key_also_set(self, fake_chat_openai) -> None:
        config = OpenDataSciConfig(provider="azure", azure_endpoint=_ENDPOINT)  # type: ignore[arg-type]
        create_azure_secondary_model(config)
        assert fake_chat_openai["model_kwargs"] == {"prompt_cache_key": _PROMPT_CACHE_KEY}


class TestCachedSystemPrompt:
    def test_returns_prompt_unchanged(self) -> None:
        assert cached_system_prompt("hello world") == "hello world"

    def test_empty_string_returned_as_is(self) -> None:
        assert cached_system_prompt("") == ""
