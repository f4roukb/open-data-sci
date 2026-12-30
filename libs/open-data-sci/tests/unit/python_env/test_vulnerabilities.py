"""Unit tests for opendatasci.python_env.vulnerabilities (osv.dev is never called)."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from opendatasci.python_env import vulnerabilities
from opendatasci.python_env.vulnerabilities import (
    Severity,
    serious_vulnerabilities,
    vulnerabilities_url,
)


@pytest.fixture
def osv(monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[dict[str, Any]]]:
    """Make osv.dev give these answers, in turn; returns the queries it will have got."""

    def answer(*responses: httpx.Response) -> list[dict[str, Any]]:
        queries: list[dict[str, Any]] = []
        remaining = iter(responses)

        def handle(request: httpx.Request) -> httpx.Response:
            queries.append(json.loads(request.content))
            return next(remaining)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        monkeypatch.setattr(vulnerabilities.httpx, "AsyncClient", lambda **_: client)
        return queries

    return answer


def _record(id_: str, *aliases: str, severity: str | None = None, **more: Any) -> dict[str, Any]:
    rating = {"database_specific": {"severity": severity}} if severity else {}
    return {"id": id_, "aliases": list(aliases), **rating, **more}


async def test_each_serious_one_is_counted_once(osv: Callable[..., Any]) -> None:
    records = [
        _record("GHSA-1", "PYSEC-1", "CVE-1", severity="HIGH"),
        _record("PYSEC-1", "CVE-1", "GHSA-1"),  # the same one, unrated
        _record("GHSA-2", "CVE-2", severity="MODERATE"),
        _record("PYSEC-2", "CVE-2"),
        _record("GHSA-3", severity="CRITICAL"),
        _record("GHSA-4", severity="CRITICAL", withdrawn="2026-01-01T00:00:00Z"),
        _record("GHSA-5", "CVE-1", severity="HIGH"),
        _record("PYSEC-6", "CVE-6"),
    ]
    queries = osv(httpx.Response(200, json={"vulns": records}))
    counts = await serious_vulnerabilities("foo", "1.0")
    assert counts == {Severity.CRITICAL: 1, Severity.HIGH: 1}
    assert queries == [{"version": "1.0", "package": {"name": "foo", "ecosystem": "PyPI"}}]


async def test_every_page_is_read(osv: Callable[..., Any]) -> None:
    queries = osv(
        httpx.Response(200, json={"next_page_token": "t"}),
        httpx.Response(200, json={"vulns": [_record("CVE-1", severity="HIGH")]}),
    )
    assert await serious_vulnerabilities("foo", "1.0") == {Severity.HIGH: 1}
    assert queries[1]["page_token"] == "t"


@pytest.mark.parametrize(
    "page",
    [
        {},
        {"vulns": None},
        {"vulns": [{"id": "PYSEC-1", "aliases": None, "database_specific": None}]},
        {"vulns": [_record("A", severity="LOW"), _record("B", severity="MODERATE")]},
    ],
)
async def test_no_serious_ones(osv: Callable[..., Any], page: dict[str, Any]) -> None:
    osv(httpx.Response(200, json=page))
    assert await serious_vulnerabilities("foo", "1.0") == {}


@pytest.mark.parametrize("response", [httpx.Response(503), httpx.Response(200, text="<html>")])
async def test_a_failed_lookup_is_not_taken_for_none_known(
    osv: Callable[..., Any], response: httpx.Response
) -> None:
    osv(response)
    assert await serious_vulnerabilities("foo", "1.0") is None


async def test_a_failure_halfway_does_not_give_a_partial_count(osv: Callable[..., Any]) -> None:
    first = {"next_page_token": "t", "vulns": [_record("CVE-1", severity="HIGH")]}
    osv(httpx.Response(200, json=first), httpx.Response(500))
    assert await serious_vulnerabilities("foo", "1.0") is None


@pytest.mark.parametrize("error", [httpx.ConnectError("offline"), httpx.ReadTimeout("slow")])
async def test_being_offline_is_a_failed_lookup(
    monkeypatch: pytest.MonkeyPatch, error: httpx.HTTPError
) -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise error

    client = httpx.AsyncClient(transport=httpx.MockTransport(fail))
    monkeypatch.setattr(vulnerabilities.httpx, "AsyncClient", lambda **_: client)
    assert await serious_vulnerabilities("foo", "1.0") is None


def test_the_link_is_to_the_exact_version() -> None:
    assert vulnerabilities_url("foo", "1.0+cpu") == "https://deps.dev/pypi/foo/1.0%2Bcpu"
