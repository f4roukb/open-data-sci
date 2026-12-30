"""Matching host names against domain patterns."""

import re


def matches_domain(host: str, pattern: str) -> bool:
    """Whether *host* matches *pattern*, as the sandbox runtime matches its
    allowlist: ``*.example.com`` covers subdomains only, not ``example.com``;
    anything else must be equal. Case is ignored."""
    host, pattern = host.lower(), pattern.lower()
    if pattern.startswith("*."):
        return host.endswith(pattern[1:])
    return host == pattern


_LABEL = r"[A-Za-z0-9_](?:[A-Za-z0-9_-]*[A-Za-z0-9_])?"
_DOMAIN_PATTERN = re.compile(rf"localhost|(?:\*\.)?{_LABEL}(?:\.{_LABEL})+")


def is_domain_pattern(text: str) -> bool:
    """Whether *text* is a pattern for :func:`matches_domain` that the sandbox
    runtime accepts: not a URL, nor as broad as ``*.com``."""
    return _DOMAIN_PATTERN.fullmatch(text) is not None
