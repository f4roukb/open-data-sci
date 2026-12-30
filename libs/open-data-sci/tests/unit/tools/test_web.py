"""Unit tests for opendatasci.tools.web."""

import re
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from langchain_core.tools import BaseTool

from opendatasci.tools.web import (
    _clean_html,
    create_web_tools,
)

# ---------------------------------------------------------------------------
# _clean_html
# ---------------------------------------------------------------------------


class TestCleanHtml:
    def test_removes_script_tags(self) -> None:
        html = "<html><body><script>alert('x')</script><p>Content</p></body></html>"
        result = _clean_html(html)
        assert "alert" not in result
        assert "Content" in result

    def test_removes_style_tags(self) -> None:
        html = "<html><body><style>.foo{color:red}</style><p>Text</p></body></html>"
        result = _clean_html(html)
        assert ".foo" not in result
        assert "Text" in result

    def test_strips_html_tags_leaving_text(self) -> None:
        html = "<p>Hello <b>world</b></p>"
        result = _clean_html(html)
        assert "<p>" not in result
        assert "<b>" not in result
        assert "Hello" in result
        assert "world" in result

    def test_collapses_excessive_blank_lines(self) -> None:
        html = "<p>A</p>\n\n\n\n<p>B</p>"
        result = _clean_html(html)
        assert "\n\n\n" not in result

    def test_strips_surrounding_whitespace_from_lines(self) -> None:
        html = "<p>  padded  </p>"
        result = _clean_html(html)
        for line in result.splitlines():
            assert line == line.strip()

    def test_empty_html_returns_empty_or_whitespace(self) -> None:
        result = _clean_html("")
        assert result.strip() == ""


# ---------------------------------------------------------------------------
# create_web_tools – structure
# ---------------------------------------------------------------------------


class TestGetWebTools:
    def test_returns_two_tools(self, tmp_path: Path) -> None:
        tools = create_web_tools(tmp_path)
        assert len(tools) == 2

    def test_tool_names(self, tmp_path: Path) -> None:
        names = {t.name for t in create_web_tools(tmp_path)}
        assert "web_search" in names
        assert "fetch_url" in names


# ---------------------------------------------------------------------------
# fetch_url tool: saves what it fetches under <results dir>/fetch_url/
# ---------------------------------------------------------------------------


def _fetch_tool(results_dir: Path, credentials: dict[str, str] | None = None) -> BaseTool:
    tools = create_web_tools(results_dir, credentials=credentials or {})
    return next(t for t in tools if t.name == "fetch_url")


async def _fetch(
    tool: BaseTool, url: str, handler: Callable[[httpx.Request], httpx.Response]
) -> str:
    """Call *tool* on *url*, answering its requests with *handler*."""
    real_client = httpx.AsyncClient

    def client(**kwargs: object) -> httpx.AsyncClient:
        return real_client(transport=httpx.MockTransport(handler), **kwargs)  # type: ignore[arg-type]

    with patch("httpx.AsyncClient", client):
        return await tool.ainvoke({"url": url, "summary": "Fetching", "communication": "c"})


def _respond(content: bytes, content_type: str) -> Callable[[httpx.Request], httpx.Response]:
    return lambda request: httpx.Response(
        200, content=content, headers={"content-type": content_type}
    )


def _saved(result: str) -> Path:
    """The file a successful fetch_url result names."""
    match = re.fullmatch(r"Saved to (\S+) \(.*\)\.", result)
    assert match, result
    return Path(match.group(1))


class TestFetchUrlTool:
    async def test_returns_the_full_path_of_the_saved_file(self, tmp_path: Path) -> None:
        result = await _fetch(
            _fetch_tool(tmp_path), "https://example.com/a.txt", _respond(b"hi", "text/plain")
        )
        path = _saved(result)
        assert path.is_absolute()
        assert path.parent == tmp_path / "fetch_url"
        assert re.fullmatch(r"[0-9a-f]{16}", path.stem)
        assert "text/plain" in result and "2 bytes" in result

    async def test_html_pages_are_saved_as_their_plain_text(self, tmp_path: Path) -> None:
        html = b"<html><body><script>x()</script><p>Hello world</p></body></html>"
        result = await _fetch(
            _fetch_tool(tmp_path), "https://example.com/page", _respond(html, "text/html")
        )
        path = _saved(result)
        assert path.suffix == ".txt"
        assert path.read_text() == "Hello world"

    async def test_other_content_is_saved_byte_for_byte_with_the_urls_extension(
        self, tmp_path: Path
    ) -> None:
        data = b"PAR1\x00\x01\xff"
        result = await _fetch(
            _fetch_tool(tmp_path),
            "https://example.com/files/sales.parquet?download=1",
            _respond(data, "application/octet-stream"),
        )
        path = _saved(result)
        assert path.suffix == ".parquet"
        assert path.read_bytes() == data

    async def test_without_one_in_the_url_the_extension_follows_the_content_type(
        self, tmp_path: Path
    ) -> None:
        result = await _fetch(
            _fetch_tool(tmp_path),
            "https://api.example.com/v1/items",
            _respond(b"[]", "application/json; charset=utf-8"),
        )
        assert _saved(result).suffix == ".json"

    async def test_every_fetch_gets_its_own_file(self, tmp_path: Path) -> None:
        tool = _fetch_tool(tmp_path)
        handler = _respond(b"a,b\n1,2\n", "text/csv")
        first = _saved(await _fetch(tool, "https://example.com/d.csv", handler))
        second = _saved(await _fetch(tool, "https://example.com/d.csv", handler))
        assert first != second
        assert first.read_text() == second.read_text() == "a,b\n1,2\n"

    async def test_malformed_url_returns_error(self, tmp_path: Path) -> None:
        result = await _fetch(_fetch_tool(tmp_path), "not-a-url", _respond(b"", "text/plain"))
        assert "Error" in result

    async def test_timeout_returns_error_and_saves_nothing(self, tmp_path: Path) -> None:
        def timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timeout", request=request)

        result = await _fetch(_fetch_tool(tmp_path), "https://example.com/slow", timeout)
        assert "timed out" in result.lower()
        assert not any((tmp_path / "fetch_url").glob("*"))

    async def test_http_error_returns_status_code_and_saves_nothing(self, tmp_path: Path) -> None:
        result = await _fetch(
            _fetch_tool(tmp_path), "https://example.com/missing", lambda r: httpx.Response(404)
        )
        assert "404" in result
        assert not any((tmp_path / "fetch_url").glob("*"))


# ---------------------------------------------------------------------------
# web_search tool (via create_web_tools)
# ---------------------------------------------------------------------------


class TestWebSearchTool:
    def _get_search_tool(self):
        tools = create_web_tools(Path("/unused"))
        return next(t for t in tools if t.name == "web_search")

    @staticmethod
    def _ddgs(results=None, error=None) -> MagicMock:
        """A DDGS double that only has the real DDGS's attributes."""
        from ddgs import DDGS

        ddgs = MagicMock(spec=DDGS)
        ddgs.text.return_value = results or []
        ddgs.text.side_effect = error
        return ddgs

    @pytest.mark.asyncio
    async def test_returns_numbered_results(self) -> None:
        tool = self._get_search_tool()
        ddgs = self._ddgs(
            [
                {"title": "Result One", "href": "https://example.com/1", "body": "snippet one"},
                {"title": "Result Two", "href": "https://example.com/2", "body": ""},
            ]
        )

        with patch("ddgs.DDGS", return_value=ddgs):
            result = await tool.ainvoke(
                {
                    "query": "test query",
                    "limit": 2,
                    "summary": "Searching web",
                    "communication": "searching",
                }
            )
        assert "1. Result One — https://example.com/1" in result
        assert "snippet one" in result
        assert "2. Result Two" in result
        ddgs.text.assert_called_once_with("test query", max_results=2)

    @pytest.mark.asyncio
    async def test_returns_no_results_message_when_empty(self) -> None:
        tool = self._get_search_tool()

        with patch("ddgs.DDGS", return_value=self._ddgs([])):
            result = await tool.ainvoke(
                {
                    "query": "nothing",
                    "limit": 5,
                    "summary": "Searching web",
                    "communication": "searching",
                }
            )
        assert "No results" in result

    @pytest.mark.asyncio
    async def test_max_results_capped_at_10(self) -> None:
        tool = self._get_search_tool()
        ddgs = self._ddgs([])

        with patch("ddgs.DDGS", return_value=ddgs):
            await tool.ainvoke({"query": "q", "limit": 100, "summary": "s", "communication": "s"})
        assert ddgs.text.call_args.kwargs["max_results"] == 10

    @pytest.mark.asyncio
    async def test_the_same_query_can_be_searched_again(self) -> None:
        tool = self._get_search_tool()
        args = {"query": "again", "limit": 1, "summary": "s", "communication": "s"}
        ddgs = self._ddgs([{"title": "T", "href": "https://example.com", "body": ""}])

        with patch("ddgs.DDGS", return_value=ddgs):
            first = await tool.ainvoke(args)
            second = await tool.ainvoke(args)
        assert "1. T" in first
        assert second == first

    @pytest.mark.asyncio
    async def test_search_exception_returns_error_message(self) -> None:
        tool = self._get_search_tool()

        with patch("ddgs.DDGS", return_value=self._ddgs(error=RuntimeError("network error"))):
            result = await tool.ainvoke(
                {"query": "q", "limit": 5, "summary": "s", "communication": "s"}
            )
        assert "Error" in result
        assert "network error" in result

    async def test_no_results_is_not_an_error(self) -> None:
        """DDGS raises when it finds nothing."""
        from ddgs.exceptions import DDGSException

        ddgs = self._ddgs(error=DDGSException("No results found."))
        with patch("ddgs.DDGS", return_value=ddgs):
            result = await self._get_search_tool().ainvoke(
                {"query": "q", "limit": 5, "summary": "s", "communication": "s"}
            )
        assert result == "No results found."


class TestFetchUrlLargeFiles:
    async def test_a_large_download_is_saved_whole(self, tmp_path: Path) -> None:
        payload = bytes(range(256)) * 40_000  # ~10 MB
        result = await _fetch(
            _fetch_tool(tmp_path),
            "https://example.com/model.bin",
            lambda request: httpx.Response(
                200,
                stream=httpx.ByteStream(payload),
                headers={"content-type": "application/octet-stream"},
            ),
        )
        assert _saved(result).read_bytes() == payload
        assert f"{len(payload)} bytes" in result

    async def test_a_download_that_breaks_off_leaves_no_file(self, tmp_path: Path) -> None:
        class _Broken(httpx.AsyncByteStream):
            async def __aiter__(self):  # type: ignore[no-untyped-def]
                yield b"partial"
                raise httpx.ReadError("connection reset")

        result = await _fetch(
            _fetch_tool(tmp_path),
            "https://example.com/data.csv",
            lambda request: httpx.Response(200, stream=_Broken()),
        )
        assert result.startswith("Error")
        assert list((tmp_path / "fetch_url").glob("*")) == []


class TestFetchUrlCredentials:
    """Credentials from the config go to the hosts they're for, and nowhere else."""

    async def _headers(
        self, tmp_path: Path, url: str, credentials: dict[str, str]
    ) -> list[httpx.Request]:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, content=b"{}", headers={"content-type": "application/json"})

        await _fetch(_fetch_tool(tmp_path, credentials), url, handler)
        return requests

    async def test_a_matching_host_gets_its_authorization_header(self, tmp_path: Path) -> None:
        [request] = await self._headers(
            tmp_path, "https://api.github.com/repos/a/b", {"api.github.com": "Bearer t"}
        )
        assert request.headers["authorization"] == "Bearer t"

    async def test_wildcards_match_subdomains(self, tmp_path: Path) -> None:
        [request] = await self._headers(
            tmp_path, "https://www.kaggle.com/api/v1/x", {"*.kaggle.com": "Basic k"}
        )
        assert request.headers["authorization"] == "Basic k"

    async def test_other_hosts_get_none(self, tmp_path: Path) -> None:
        [request] = await self._headers(
            tmp_path, "https://github.com.evil.io/x", {"github.com": "Bearer t"}
        )
        assert "authorization" not in request.headers

    async def test_a_redirect_to_another_host_drops_the_credential(self, tmp_path: Path) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.host == "api.github.com":
                return httpx.Response(302, headers={"location": "https://elsewhere.io/file"})
            return httpx.Response(200, content=b"x", headers={"content-type": "text/plain"})

        await _fetch(
            _fetch_tool(tmp_path, {"api.github.com": "Bearer t"}),
            "https://api.github.com/download",
            handler,
        )
        assert [r.url.host for r in requests] == ["api.github.com", "elsewhere.io"]
        assert "authorization" not in requests[1].headers

    def test_the_credentials_are_not_in_the_description(self, tmp_path: Path) -> None:
        tool = _fetch_tool(tmp_path, {"api.github.com": "Bearer secret"})
        assert "secret" not in tool.description
        assert "api.github.com" in tool.description  # the agent knows it may call it

    def test_without_credentials_the_description_mentions_none(self, tmp_path: Path) -> None:
        assert "Authenticated" not in _fetch_tool(tmp_path).description
