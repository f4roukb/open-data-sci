"""Unit tests for opendatasci._utils.s3_utils."""

import pytest
from botocore.exceptions import ClientError

from opendatasci._utils.s3_utils import is_missing_key, normalize_key


def _error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code}}, "GetObject")


class TestIsMissingKey:
    @pytest.mark.parametrize("code", ["404", "NoSuchKey"])
    def test_missing(self, code: str) -> None:
        assert is_missing_key(_error(code))

    def test_other_errors(self) -> None:
        assert not is_missing_key(_error("AccessDenied"))


class TestNormalizeKey:
    @pytest.mark.parametrize(
        ("path", "expected"),
        [("a/b.md", "a/b.md"), ("a/../b.md", "b.md"), ("./a//b", "a/b"), (".", ".")],
    )
    def test_paths_within_the_root(self, path: str, expected: str) -> None:
        assert normalize_key(path) == expected

    @pytest.mark.parametrize("path", ["/etc/passwd", "..", "../x", "a/../../x"])
    def test_paths_escaping_the_root(self, path: str) -> None:
        assert normalize_key(path) is None
