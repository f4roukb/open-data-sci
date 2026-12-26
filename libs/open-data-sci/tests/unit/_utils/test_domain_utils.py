"""Unit tests for opendatasci._utils.domain_utils."""

import pytest

from opendatasci._utils.domain_utils import matches_domain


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
