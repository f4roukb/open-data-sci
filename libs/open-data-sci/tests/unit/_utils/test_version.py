"""Unit tests for opendatasci._utils.version."""

import importlib.metadata
from unittest.mock import patch

import opendatasci
from opendatasci._utils.version import package_version


class TestPackageVersion:
    def test_is_the_installed_version(self) -> None:
        with patch.object(importlib.metadata, "version", return_value="1.2.3"):
            assert package_version() == "1.2.3"

    def test_is_unknown_when_the_package_is_not_installed(self) -> None:
        with patch.object(
            importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError
        ):
            assert package_version() == "unknown"

    def test_is_the_package_dunder_version(self) -> None:
        assert opendatasci.__version__ == importlib.metadata.version("open-data-sci")
