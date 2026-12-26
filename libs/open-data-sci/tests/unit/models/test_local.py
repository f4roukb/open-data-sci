"""Unit tests for opendatasci.models.local factory functions (Ollama and OpenAI-compatible servers)."""

import sys
from unittest.mock import MagicMock

import httpx
import pytest

import opendatasci.models.local as local_module
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import SECONDARY_MAX_TOKENS, ModelListUnavailableError
from opendatasci.models.local import (
    create_ollama_model,
    create_openai_compatible_model,
    list_openai_compatible_models,
)


@pytest.fixture
def fake_chat_ollama(monkeypatch):
    """Insert a fake ``langchain_ollama`` module with a recording ``ChatOllama``."""
    captured: dict = {}

    def _ctor(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatOllama", **kwargs)

    fake_module = MagicMock(name="langchain_ollama_stub")
    fake_module.ChatOllama = _ctor
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)
    return captured


@pytest.fixture
def fake_chat_openai_compatible(monkeypatch):
    """Insert a fake ``langchain_openai`` module with a recording ``ChatOpenAI``."""
    captured: dict = {}

    def _ctor(**kwargs):
        captured.update(kwargs)
        return MagicMock(name="ChatOpenAI", **kwargs)

    fake_module = MagicMock(name="langchain_openai_stub")
    fake_module.ChatOpenAI = _ctor
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_module)
    return captured


class TestCreateOllamaPrimaryModel:
    def test_uses_resolved_model(self, fake_chat_ollama) -> None:
        config = OpenDataSciConfig(provider="ollama", model="llama3-test")  # type: ignore[arg-type]
        create_ollama_model(config)
        assert fake_chat_ollama["model"] == "llama3-test"

    def test_falls_back_to_provider_default(self, fake_chat_ollama) -> None:
        config = OpenDataSciConfig(provider="ollama")  # type: ignore[arg-type]
        create_ollama_model(config)
        assert fake_chat_ollama["model"] == config.model

    def test_temperature_not_sent(self, fake_chat_ollama) -> None:
        config = OpenDataSciConfig(provider="ollama")  # type: ignore[arg-type]
        create_ollama_model(config)
        assert "temperature" not in fake_chat_ollama

    def test_base_url_from_config(self, fake_chat_ollama, monkeypatch) -> None:
        monkeypatch.delenv("OPENDATASCI_LLM_SERVER_BASE_URL", raising=False)
        config = OpenDataSciConfig(provider="ollama", llm_server_base_url="http://custom:11434")  # type: ignore[arg-type]
        create_ollama_model(config)
        assert fake_chat_ollama["base_url"] == "http://custom:11434"

    def test_base_url_from_env_var(self, fake_chat_ollama, monkeypatch) -> None:
        monkeypatch.setenv("OPENDATASCI_LLM_SERVER_BASE_URL", "http://env-host:11434")
        config = OpenDataSciConfig(provider="ollama")  # type: ignore[arg-type]
        create_ollama_model(config)
        assert fake_chat_ollama["base_url"] == "http://env-host:11434"

    def test_base_url_defaults_to_localhost(self, fake_chat_ollama, monkeypatch) -> None:
        monkeypatch.delenv("OPENDATASCI_LLM_SERVER_BASE_URL", raising=False)
        config = OpenDataSciConfig(provider="ollama")  # type: ignore[arg-type]
        create_ollama_model(config)
        assert fake_chat_ollama["base_url"] == "http://localhost:11434"


class TestCreateOllamaSecondaryModel:
    def test_uses_resolved_secondary_model(self, fake_chat_ollama) -> None:
        config = OpenDataSciConfig(provider="ollama", secondary_model="phi3-test")  # type: ignore[arg-type]
        create_ollama_model(config, secondary=True)
        assert fake_chat_ollama["model"] == "phi3-test"

    def test_temperature_not_sent(self, fake_chat_ollama) -> None:
        create_ollama_model(OpenDataSciConfig(provider="ollama"), secondary=True)  # type: ignore[arg-type]
        assert "temperature" not in fake_chat_ollama

    def test_num_predict_capped(self, fake_chat_ollama) -> None:
        create_ollama_model(OpenDataSciConfig(provider="ollama"), secondary=True)  # type: ignore[arg-type]
        assert fake_chat_ollama["num_predict"] == SECONDARY_MAX_TOKENS

    def test_base_url_defaults_to_localhost(self, fake_chat_ollama, monkeypatch) -> None:
        monkeypatch.delenv("OPENDATASCI_LLM_SERVER_BASE_URL", raising=False)
        create_ollama_model(OpenDataSciConfig(provider="ollama"), secondary=True)  # type: ignore[arg-type]
        assert fake_chat_ollama["base_url"] == "http://localhost:11434"


class TestCreateOpenAICompatiblePrimaryModel:
    def test_uses_resolved_model(self, fake_chat_openai_compatible) -> None:
        config = OpenDataSciConfig(provider="openai_compatible_server", model="llama-test")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["model"] == "llama-test"

    def test_falls_back_to_provider_default(self, fake_chat_openai_compatible) -> None:
        config = OpenDataSciConfig(provider="openai_compatible_server")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["model"] == config.model

    def test_temperature_not_sent(self, fake_chat_openai_compatible) -> None:
        config = OpenDataSciConfig(provider="openai_compatible_server")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert "temperature" not in fake_chat_openai_compatible

    def test_base_url_from_config(self, fake_chat_openai_compatible, monkeypatch) -> None:
        monkeypatch.delenv("OPENDATASCI_LLM_SERVER_BASE_URL", raising=False)
        config = OpenDataSciConfig(
            provider="openai_compatible_server", llm_server_base_url="http://custom:8000/v1"
        )  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["base_url"] == "http://custom:8000/v1"

    def test_base_url_from_env_var(self, fake_chat_openai_compatible, monkeypatch) -> None:
        monkeypatch.setenv("OPENDATASCI_LLM_SERVER_BASE_URL", "http://gpu-server:8000/v1")
        config = OpenDataSciConfig(provider="openai_compatible_server")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["base_url"] == "http://gpu-server:8000/v1"

    def test_base_url_defaults_to_localhost(self, fake_chat_openai_compatible, monkeypatch) -> None:
        monkeypatch.delenv("OPENDATASCI_LLM_SERVER_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        config = OpenDataSciConfig(provider="openai_compatible_server")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["base_url"] == "http://localhost:8000/v1"

    def test_api_key_defaults_to_empty(self, fake_chat_openai_compatible, monkeypatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        config = OpenDataSciConfig(provider="openai_compatible_server")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["api_key"].get_secret_value() == "EMPTY"

    def test_api_key_is_the_servers_own(self, fake_chat_openai_compatible) -> None:
        config = OpenDataSciConfig(
            provider="openai_compatible_server", llm_server_api_key="my-server-token"
        )  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["api_key"].get_secret_value() == "my-server-token"

    def test_api_key_from_env_var(self, fake_chat_openai_compatible, monkeypatch) -> None:
        monkeypatch.setenv("OPENDATASCI_LLM_SERVER_API_KEY", "env-token")
        config = OpenDataSciConfig(provider="openai_compatible_server")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["api_key"].get_secret_value() == "env-token"

    def test_the_openai_key_is_never_sent_to_the_server(
        self, fake_chat_openai_compatible, monkeypatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-real-openai-key")
        config = OpenDataSciConfig(provider="openai_compatible_server")  # type: ignore[arg-type]
        create_openai_compatible_model(config)
        assert fake_chat_openai_compatible["api_key"].get_secret_value() == "EMPTY"


class TestCreateOpenAICompatibleSecondaryModel:
    def test_uses_resolved_secondary_model(self, fake_chat_openai_compatible) -> None:
        config = OpenDataSciConfig(
            provider="openai_compatible_server", secondary_model="llama-mini-test"
        )  # type: ignore[arg-type]
        create_openai_compatible_model(config, secondary=True)
        assert fake_chat_openai_compatible["model"] == "llama-mini-test"

    def test_temperature_not_sent(self, fake_chat_openai_compatible) -> None:
        create_openai_compatible_model(
            OpenDataSciConfig(provider="openai_compatible_server"), secondary=True
        )  # type: ignore[arg-type]
        assert "temperature" not in fake_chat_openai_compatible

    def test_max_tokens_capped(self, fake_chat_openai_compatible) -> None:
        create_openai_compatible_model(
            OpenDataSciConfig(provider="openai_compatible_server"), secondary=True
        )  # type: ignore[arg-type]
        assert fake_chat_openai_compatible["max_tokens"] == SECONDARY_MAX_TOKENS

    def test_base_url_defaults_to_localhost(self, fake_chat_openai_compatible, monkeypatch) -> None:
        monkeypatch.delenv("OPENDATASCI_LLM_SERVER_BASE_URL", raising=False)
        create_openai_compatible_model(
            OpenDataSciConfig(provider="openai_compatible_server"), secondary=True
        )  # type: ignore[arg-type]
        assert fake_chat_openai_compatible["base_url"] == "http://localhost:8000/v1"


class TestListOpenAICompatibleModels:
    """The models a server lists at ``<base URL>/models``."""

    @pytest.fixture
    def get(self, monkeypatch):
        calls: list[dict] = []
        response = {"value": httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})}

        def fake_get(url, **kwargs):
            calls.append({"url": url, **kwargs})
            outcome = response["value"]
            if isinstance(outcome, Exception):
                raise outcome
            outcome.request = httpx.Request("GET", url)
            return outcome

        monkeypatch.setattr(local_module.httpx, "get", fake_get)
        return calls, response

    def test_lists_the_served_models_sorted(self, get) -> None:
        calls, _ = get
        models = list_openai_compatible_models({"llm_server_base_url": "http://box:8080/v1/"})
        assert models == ["a", "b"]
        assert calls[0]["url"] == "http://box:8080/v1/models"
        assert "Authorization" not in calls[0]["headers"]

    def test_defaults_to_localhost(self, get) -> None:
        calls, _ = get
        list_openai_compatible_models({})
        assert calls[0]["url"] == "http://localhost:8000/v1/models"

    def test_sends_the_server_api_key(self, get) -> None:
        calls, _ = get
        list_openai_compatible_models(
            {"llm_server_base_url": "http://box/v1", "llm_server_api_key": "tok"}
        )
        assert calls[0]["headers"]["Authorization"] == "Bearer tok"

    def test_a_server_listing_nothing_gives_nothing(self, get) -> None:
        _, response = get
        response["value"] = httpx.Response(200, json={"data": []})
        assert list_openai_compatible_models({"llm_server_base_url": "http://box/v1"}) == []

    @pytest.mark.parametrize(
        ("outcome", "reason"),
        [
            (httpx.ConnectError("refused"), "Nothing answers at http://box/v1"),
            (httpx.ReadTimeout("slow"), "http://box/v1 didn't answer within 3 seconds"),
            (httpx.Response(401, json={}), "http://box/v1 refused the API key"),
            (httpx.Response(403, json={}), "http://box/v1 refused the API key"),
            (httpx.Response(404, json={}), "http://box/v1 answered 404"),
            (httpx.Response(200, text="not json"), "http://box/v1 didn't answer with a model list"),
            (httpx.Response(200, json={"x": 1}), "http://box/v1 didn't answer with a model list"),
            (
                httpx.Response(200, json={"data": [{"name": "no id"}]}),
                "http://box/v1 didn't answer with a model list",
            ),
        ],
    )
    def test_says_why_when_the_server_cannot_say(self, get, outcome, reason) -> None:
        _, response = get
        response["value"] = outcome
        with pytest.raises(ModelListUnavailableError) as raised:
            list_openai_compatible_models({"llm_server_base_url": "http://box/v1"})
        assert str(raised.value) == reason
