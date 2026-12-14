"""Unit tests for ``opendatasci._utils.package_extras_utils``."""

from collections.abc import Iterator
from unittest.mock import patch

import pytest

from opendatasci._utils.package_extras_utils import host_has_deep_learning_framework


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    host_has_deep_learning_framework.cache_clear()
    yield
    host_has_deep_learning_framework.cache_clear()


class TestHostHasDeepLearningFramework:
    def test_true_when_one_framework_is_importable(self) -> None:
        def find_spec(name: str) -> object | None:
            return object() if name == "jax" else None

        with patch("importlib.util.find_spec", side_effect=find_spec):
            assert host_has_deep_learning_framework() is True

    def test_false_when_none_is_importable(self) -> None:
        with patch("importlib.util.find_spec", return_value=None):
            assert host_has_deep_learning_framework() is False
