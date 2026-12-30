"""Unit tests for opendatasci._utils.domain_utils."""

import pytest

from opendatasci._utils.domain_utils import is_domain_pattern, matches_domain


@pytest.mark.parametrize(
    ("host", "pattern", "matches"),
    [
        ("github.com", "github.com", True),
        ("GitHub.com", "github.com", True),
        ("github.com", "GitHub.com", True),
        ("api.github.com", "github.com", False),
        ("api.github.com", "*.github.com", True),
        ("a.b.github.com", "*.github.com", True),
        ("github.com", "*.github.com", False),  # subdomains only
        ("evilgithub.com", "*.github.com", False),
        ("github.com.evil.io", "github.com", False),
    ],
)
def test_matches_as_the_sandbox_runtime_does(host: str, pattern: str, matches: bool) -> None:
    assert matches_domain(host, pattern) is matches


@pytest.mark.parametrize(
    "text", ["example.com", "*.example.com", "localhost", "a-b.c_d.org", "10.0.0.1"]
)
def test_domain_patterns(text: str) -> None:
    assert is_domain_pattern(text)


@pytest.mark.parametrize(
    "text",
    [
        "https://example.com",
        "example.com/a",
        "example.com:80",
        "*.com",
        "*",
        "com",
        "",
        "a..b",
        "a.*.b",
    ],
)
def test_what_is_not_a_domain_pattern(text: str) -> None:
    assert not is_domain_pattern(text)
