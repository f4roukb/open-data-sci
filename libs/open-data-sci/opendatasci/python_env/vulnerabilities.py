"""Known vulnerabilities of PyPI packages, from https://osv.dev."""

import logging
from collections import Counter
from enum import StrEnum
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

_OSV_QUERY_URL = "https://api.osv.dev/v1/query"
_TIMEOUT = 10.0


class Severity(StrEnum):
    """How bad a vulnerability is, of those worth telling the user about."""

    CRITICAL = "critical"
    HIGH = "high"


def vulnerabilities_url(name: str, version: str) -> str:
    """A page listing what is known of *version* of the PyPI package *name*, from the same data."""
    return f"https://deps.dev/pypi/{quote(name)}/{quote(version)}"


async def serious_vulnerabilities(name: str, version: str) -> Counter[Severity] | None:
    """How many critical and high vulnerabilities are known in *version* of the
    PyPI package *name*; ``None`` (logged) when they can't be looked up."""
    query: dict[str, Any] = {"version": version, "package": {"name": name, "ecosystem": "PyPI"}}
    records: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            while True:
                response = await client.post(_OSV_QUERY_URL, json=query)
                response.raise_for_status()
                page = response.json()
                records += page.get("vulns") or []
                if not (token := page.get("next_page_token")):
                    return _serious(records)
                query["page_token"] = token
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("Couldn't look up the vulnerabilities of %s %s: %r", name, version, exc)
        return None


def _serious(records: list[dict[str, Any]]) -> Counter[Severity]:
    seen: set[str] = set()  # several records may be about one vulnerability
    counts: Counter[Severity] = Counter()
    for record in records:
        rating = str((record.get("database_specific") or {}).get("severity")).lower()
        ids = {record["id"], *(record.get("aliases") or [])}
        if rating not in list(Severity) or record.get("withdrawn") or ids & seen:
            continue
        seen |= ids
        counts[Severity(rating)] += 1
    return counts
