"""Unit tests for the TUI config tree's model picker."""

import pytest

from opendatasci._tui.config.config_tree import build_model_leaf
from opendatasci.configs import DEFAULT_MODEL, DEFAULT_SECONDARY_MODEL
from opendatasci.models.providers import Provider


def _options(provider: Provider) -> list[str]:
    leaf = build_model_leaf("model", "provider")
    assert leaf.options_provider is not None
    return [o.value for o in leaf.options_provider({"provider": provider.value})]


class TestModelPicker:
    @pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.BEDROCK, Provider.OPENAI])
    def test_offers_primary_and_secondary_defaults(self, provider: Provider) -> None:
        assert _options(provider) == sorted(
            {DEFAULT_MODEL[provider], DEFAULT_SECONDARY_MODEL[provider]}
        )

    def test_unknown_provider_has_no_options(self) -> None:
        leaf = build_model_leaf("model", "provider")
        assert leaf.options_provider is not None
        assert leaf.options_provider({"provider": "nope"}) == []
