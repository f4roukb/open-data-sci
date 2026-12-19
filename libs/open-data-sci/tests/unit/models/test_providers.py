"""Unit tests for opendatasci.entities.providers: the provider table."""

import pytest

from opendatasci._utils.import_utils import import_function
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS, Provider


def test_every_provider_has_a_spec() -> None:
    assert set(PROVIDER_SPECS) == set(Provider)


@pytest.mark.parametrize("provider", Provider)
class TestProviderSpecs:
    def test_the_functions_it_names_exist(self, provider: Provider) -> None:
        spec = PROVIDER_SPECS[provider]
        assert callable(import_function(spec.constructor))
        assert spec.prompt_cacher is None or callable(import_function(spec.prompt_cacher))

    def test_the_settings_it_needs_are_config_fields(self, provider: Provider) -> None:
        fields = {field.field for field in PROVIDER_SPECS[provider].required_fields}
        assert fields <= set(OpenDataSciConfig.model_fields)
