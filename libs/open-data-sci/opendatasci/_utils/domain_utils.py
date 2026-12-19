"""Matching host names against domain patterns."""


def matches_domain(host: str, pattern: str) -> bool:
    """Whether *host* matches *pattern*, as the sandbox runtime matches its
    allowlist: ``*.example.com`` covers subdomains only, not ``example.com``;
    anything else must be equal. Case is ignored."""
    host, pattern = host.lower(), pattern.lower()
    if pattern.startswith("*."):
        return host.endswith(pattern[1:])
    return host == pattern
