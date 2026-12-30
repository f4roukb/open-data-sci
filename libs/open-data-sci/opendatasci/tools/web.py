"""Web tools: web_search and fetch_url."""

import asyncio
import mimetypes
import re
import uuid
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, ClassVar, override
from urllib.parse import urlsplit

from annotated_types import Ge
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, model_validator

from opendatasci._utils.domain_utils import matches_domain
from opendatasci.tools.base import OpenDataSciBaseTool

_SEARCH_limit: int = 10
_SEARCH_SNIPPET_MAX_CHARS: int = 300


def _clean_html(content: str) -> str:
    """Return clean plain text extracted from *content* (HTML)."""
    try:
        from lxml import html as lxml_html

        doc = lxml_html.fromstring(content)
        for el in doc.xpath(
            "//script | //style | //nav | //header | //footer | //aside | //noscript"
        ):
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)
        text: str = doc.text_content()
    except Exception:
        text = re.sub(
            r"<\s*script\b[^>]*>.*?<\s*/\s*script\b[^>]*>",
            "",
            content,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text = re.sub(
            r"<\s*style\b[^>]*>.*?<\s*/\s*style\b[^>]*>", "", text, flags=re.DOTALL | re.IGNORECASE
        )
        text = re.sub(r"<[^>]+>", "", text)

    lines = [ln.strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


async def _web_search_impl(query: str, limit: int) -> str:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    n = max(1, min(int(limit), _SEARCH_limit))
    try:
        # DDGS is synchronous: search in a thread, off the event loop.
        results = await asyncio.to_thread(DDGS().text, query, max_results=n)
    except DDGSException as exc:
        if "No results" in str(exc):  # it has no exception of its own
            return "No results found."
        raise ToolException(f"Error performing web search: {type(exc).__name__}: {exc}") from exc
    except Exception as exc:
        raise ToolException(f"Error performing web search: {type(exc).__name__}: {exc}") from exc

    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        line = f"{i}. {r['title']} — {r['href']}"
        body = (r.get("body") or "").strip()[:_SEARCH_SNIPPET_MAX_CHARS]
        if body:
            line += f"\n   {body}"
        lines.append(line)
    return "\n".join(lines)


def _extension(url: str, content_type: str) -> str:
    """The file extension for what *url* returned: the URL's own, else the
    content type's. HTML is saved as its plain text, so ``.txt``."""
    if "html" in content_type:
        return ".txt"
    suffix = PurePosixPath(urlsplit(url).path).suffix
    if suffix:
        return suffix
    return mimetypes.guess_extension(content_type.split(";", 1)[0].strip()) or ""


def _credential(url: str, credentials: dict[str, str]) -> str | None:
    """The ``Authorization`` value for *url*'s host, if one of *credentials* matches."""
    host = urlsplit(url).hostname or ""
    return next((v for pattern, v in credentials.items() if matches_domain(host, pattern)), None)


async def _fetch_to_file(url: str, folder: Path, credentials: dict[str, str]) -> str:
    """Fetch *url* into a new file in *folder* and say where it is.

    Anything but HTML streams to the file, so large datasets and models never
    sit in memory. A matching credential goes in the ``Authorization`` header;
    httpx drops it if a redirect leads to another host.
    """
    import httpx

    if not (url.startswith("http://") or url.startswith("https://")):
        raise ToolException(f"Error: '{url}' is not a valid http(s) URL.")

    headers = {"User-Agent": "Mozilla/5.0 (compatible; OpenDataSci/1.0)"}
    if (credential := _credential(url, credentials)) is not None:
        headers["Authorization"] = credential
    await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
    path: Path | None = None
    try:
        async with (
            httpx.AsyncClient(follow_redirects=True, timeout=20) as client,
            client.stream("GET", url, headers=headers) as response,
        ):
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            path = folder / f"{uuid.uuid4().hex[:16]}{_extension(url, content_type)}"
            if "html" in content_type:
                await response.aread()
                text = _clean_html(response.text).encode("utf-8")
                await asyncio.to_thread(path.write_bytes, text)
                size = len(text)
            else:
                size = 0
                with await asyncio.to_thread(path.open, "wb") as file:
                    async for chunk in response.aiter_bytes():
                        await asyncio.to_thread(file.write, chunk)
                        size += len(chunk)
    except Exception as exc:
        if path is not None:
            path.unlink(missing_ok=True)
        if isinstance(exc, httpx.TimeoutException):
            raise ToolException("Error: Request timed out after 20 seconds.") from exc
        if isinstance(exc, httpx.HTTPStatusError):
            raise ToolException(f"Error: HTTP {exc.response.status_code} fetching {url}") from exc
        raise ToolException(f"Error fetching URL: {type(exc).__name__}: {exc}") from exc
    return f"Saved to {path} ({content_type or 'unknown type'}, {size} bytes)."


class WebSearchTool(OpenDataSciBaseTool):
    """Search the web for resources, documentation, data sources, or reference pages."""

    class CallArgs(BaseModel):
        query: str
        summary: str
        communication: str | None = None
        limit: Annotated[int, Ge(1)] = 10

    TOOL_NAME: ClassVar[str] = "web_search"
    name: str = TOOL_NAME
    description: str = """\
Search the web for resources, documentation, data sources, or reference pages.

Returns titles, URLs, and short snippets. Follow up with ``fetch_url`` to retrieve full content.

# When to use this tool
- To discover data sources, APIs, documentation, or research papers.
- When you don't know the exact URL of the resource you need.

# How to use this tool
- Keep queries specific: include key terms rather than full sentences.
- Follow up with ``fetch_url`` on the most relevant result to get full content.

Args:
    query:         Search query (natural language or keywords).
    summary:       3-4 word status label (e.g. "Searching BLS data").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "The workspace has no prices yet, so let me search for a data source.").
    limit:         Number of results to return.\
"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _arun(
        self,
        query: str,
        summary: str,
        communication: str | None = None,
        limit: int = 10,
        **kwargs: Any,
    ) -> str:
        return await _web_search_impl(query, limit)


class FetchUrlTool(OpenDataSciBaseTool):
    """Fetch a URL into a file and return its path."""

    class CallArgs(BaseModel):
        url: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "fetch_url"
    name: str = TOOL_NAME
    description: str = """\
Fetch a URL into a new file and return the file's full path.

HTML pages are saved as their plain text; anything else (CSV, JSON, Parquet,
zip, ...) is saved as is. Read a text result with ``read_file`` and that path,
or load data with ``execute`` (e.g. ``pandas.read_csv(path)``).

# When to use this tool
- When you have a specific URL to retrieve.
- To read documentation, papers, or data from a page found via ``web_search``.
- To download a dataset to analyse.

Args:
    url:           Full URL to fetch.
    summary:       3-4 word status label (e.g. "Fetching BLS report").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me fetch this research paper.").\
"""
    args_schema: type[BaseModel] = CallArgs

    # Where fetched files go: <results_dir>/fetch_url/.
    results_dir: Path
    # Host pattern -> Authorization header value. Never shown to the agent.
    credentials: dict[str, str] = {}

    @model_validator(mode="after")
    def _describe(self) -> "FetchUrlTool":
        if self.credentials:
            hosts = ", ".join(self.credentials)
            self.description += (
                f"\n\nAuthenticated as the user on: {hosts}. Requests there carry "
                "the user's credentials, so APIs on these hosts (e.g. "
                "https://api.github.com/...) answer as for the user."
            )
        return self

    @override
    async def _arun(
        self, url: str, summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        return await _fetch_to_file(url, self.results_dir / self.TOOL_NAME, self.credentials)


def create_web_tools(
    results_dir: Path, *, credentials: dict[str, str] | None = None
) -> list[BaseTool]:
    """Return the web_search and fetch_url tools.

    ``fetch_url`` saves what it fetches under *results_dir*, in its own folder,
    and sends *credentials* (host pattern -> ``Authorization`` value, e.g. the
    config's ``fetch_url_credentials``) to the matching hosts.
    """
    return [
        WebSearchTool(),
        FetchUrlTool(results_dir=results_dir, credentials=dict(credentials or {})),
    ]
