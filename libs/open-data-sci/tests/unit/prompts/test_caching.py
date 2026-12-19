"""Unit tests for the cached_system_prompt dispatcher in opendatasci.prompts.caching.

The Anthropic and Bedrock formats are tested in test_anthropic and test_aws.
"""

import pytest

from opendatasci.entities.providers import Provider
from opendatasci.prompts.caching import cached_system_prompt

_PROMPT = "system prompt body"


class TestDispatcher:
    @pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.BEDROCK])
    def test_breakpoint_providers_return_structured_content(self, provider: Provider) -> None:
        content = cached_system_prompt(_PROMPT, provider)
        assert isinstance(content, list)
        assert any(isinstance(b, dict) and b.get("text") == _PROMPT for b in content)

    @pytest.mark.parametrize(
        "provider",
        [
            Provider.OPENAI,
            Provider.GEMINI,
            Provider.VERTEXAI,
            Provider.AZURE,
            Provider.OLLAMA,
            Provider.OPENAI_COMPATIBLE_SERVER,
        ],
    )
    def test_automatic_providers_return_plain_string(self, provider: Provider) -> None:
        assert cached_system_prompt(_PROMPT, provider) == _PROMPT
