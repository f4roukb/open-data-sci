"""Unit tests for opendatasci.tools.web."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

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
    def test_returns_two_tools(self) -> None:
        tools = create_web_tools()
        assert len(tools) == 2

    def test_tool_names(self) -> None:
        names = {t.name for t in create_web_tools()}
        assert "web_search" in names
        assert "fetch_url" in names


# ---------------------------------------------------------------------------
# fetch_url tool (via create_web_tools)
# ---------------------------------------------------------------------------


class TestFetchUrlTool:
    def _get_fetch_tool(self):
        tools = create_web_tools()
        return next(t for t in tools if t.name == "fetch_url")

    @pytest.mark.asyncio
    async def test_malformed_url_returns_error(self) -> None:
        tool = self._get_fetch_tool()
        result = await tool.ainvoke(
            {
                "url": "not-a-url",
                "summary": "Fetching page",
                "communication": "fetching",
            }
        )
        assert "Error" in result

    @pytest.mark.asyncio
    async def test_any_domain_returns_content(self) -> None:
        tool = self._get_fetch_tool()
        mock_response = MagicMock()
        mock_response.text = "<html><body><p>Hello world</p></body></html>"
        mock_response.headers = {"content-type": "text/html"}
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.ainvoke(
                {
                    "url": "https://example.com/anything",
                    "summary": "Fetching page",
                    "communication": "fetching",
                }
            )
        assert "Hello world" in result

    @pytest.mark.asyncio
    async def test_timeout_returns_error_message(self) -> None:
        tool = self._get_fetch_tool()
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=httpx.TimeoutException("timeout"))
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.ainvoke(
                {
                    "url": "https://github.com/user/repo",
                    "summary": "Fetching GitHub repo",
                    "communication": "fetching",
                }
            )
        assert "timed out" in result.lower()

    @pytest.mark.asyncio
    async def test_http_error_returns_status_code(self) -> None:
        tool = self._get_fetch_tool()
        mock_response = MagicMock()
        mock_response.status_code = 404

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=httpx.HTTPStatusError(
                "Not Found", request=MagicMock(), response=mock_response
            )
        )
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.ainvoke(
                {
                    "url": "https://github.com/user/repo",
                    "summary": "Fetching GitHub repo",
                    "communication": "fetching",
                }
            )
        assert "404" in result

    @pytest.mark.asyncio
    async def test_non_html_response_returned_as_is(self) -> None:
        tool = self._get_fetch_tool()
        mock_response = MagicMock()
        mock_response.text = "col1,col2\n1,2\n3,4"
        mock_response.headers = {"content-type": "text/csv"}
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("httpx.AsyncClient", return_value=mock_client):
            result = await tool.ainvoke(
                {
                    "url": "https://raw.githubusercontent.com/data.csv",
                    "summary": "Fetching CSV file",
                    "communication": "fetching",
                }
            )
        assert "col1,col2" in result


# ---------------------------------------------------------------------------
# web_search tool (via create_web_tools)
# ---------------------------------------------------------------------------


class TestWebSearchTool:
    def _get_search_tool(self):
        tools = create_web_tools()
        return next(t for t in tools if t.name == "web_search")

    @staticmethod
    def _ddgs(results=None, error=None) -> MagicMock:
        """A DDGS double that only has the real DDGS's attributes."""
        from duckduckgo_search import DDGS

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

        with patch("duckduckgo_search.DDGS", return_value=ddgs):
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

        with patch("duckduckgo_search.DDGS", return_value=self._ddgs([])):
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

        with patch("duckduckgo_search.DDGS", return_value=ddgs):
            await tool.ainvoke({"query": "q", "limit": 100, "summary": "s", "communication": "s"})
        assert ddgs.text.call_args.kwargs["max_results"] == 10

    @pytest.mark.asyncio
    async def test_the_same_query_can_be_searched_again(self) -> None:
        tool = self._get_search_tool()
        args = {"query": "again", "limit": 1, "summary": "s", "communication": "s"}
        ddgs = self._ddgs([{"title": "T", "href": "https://example.com", "body": ""}])

        with patch("duckduckgo_search.DDGS", return_value=ddgs):
            first = await tool.ainvoke(args)
            second = await tool.ainvoke(args)
        assert "1. T" in first
        assert second == first

    @pytest.mark.asyncio
    async def test_search_exception_returns_error_message(self) -> None:
        tool = self._get_search_tool()

        with patch(
            "duckduckgo_search.DDGS", return_value=self._ddgs(error=RuntimeError("network error"))
        ):
            result = await tool.ainvoke(
                {"query": "q", "limit": 5, "summary": "s", "communication": "s"}
            )
        assert "Error" in result
        assert "network error" in result
