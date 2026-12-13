"""Workspace navigation tools: list and search the files of a desktop workspace."""

import asyncio
import fnmatch
import re
from pathlib import Path
from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from opendatasci.tools.base import OpenDataSciBaseTool


class ListWorkspaceFilesTool(OpenDataSciBaseTool):
    """Map the active workspace: list all files and directories with sizes."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "list_workspace_files"
    name: str = TOOL_NAME
    description: str = """\
Map the active workspace: list all files and directories with sizes.

Call when you need to know what files are available in the workspace,
and before referencing workspace paths in code.
Hidden directories (dot-prefixed) are excluded.

Args:
    summary:       3-4 word status label (e.g. "Listing workspace files").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me check what files are available.").\
"""
    args_schema: type[BaseModel] = CallArgs

    workspace_path: Path | None

    @override
    async def _arun(self, summary: str, communication: str | None = None, **kwargs: Any) -> str:
        path = self.workspace_path
        if path is None:
            return "No active workspace."
        try:
            entries = sorted(
                (
                    f
                    for f in path.rglob("*")
                    if not any(part.startswith(".") for part in f.relative_to(path).parts)
                ),
                key=lambda f: (f.is_dir(), str(f).lower()),
            )
            if not entries:
                return f"Workspace '{path.name}' is empty."
            lines = [f"Files in workspace '{path.name}':"]
            for entry in entries:
                if entry.is_dir():
                    lines.append(f"  {entry}/")
                else:
                    size = entry.stat().st_size
                    if size < 1024:
                        size_str = f"{size} B"
                    elif size < 1024**2:
                        size_str = f"{size / 1024:.1f} KB"
                    else:
                        size_str = f"{size / 1024**2:.1f} MB"
                    lines.append(f"  {entry}  ({size_str})")
            return "\n".join(lines)
        except Exception as exc:
            return f"Error listing workspace files: {type(exc).__name__}: {exc}"


_GREP_MAX_MATCHES = 200
_GREP_MAX_LINE_CHARS = 300
_GREP_MAX_FILE_BYTES = 10 * 1024 * 1024


class GrepTool(OpenDataSciBaseTool):
    """Search the text files of the workspace for a regular expression."""

    class CallArgs(BaseModel):
        pattern: str
        summary: str
        communication: str | None = None
        path: str = "."
        glob: str | None = None
        ignore_case: bool = False

    TOOL_NAME: ClassVar[str] = "grep"
    name: str = TOOL_NAME
    description: str = f"""\
Search the workspace's text files for a regular expression.

Returns matching lines as ``path:line: text``, with paths relative to the
workspace root, ready for read_file. Hidden files and directories
(dot-prefixed), binary files and files over 10 MB are skipped. At most
{_GREP_MAX_MATCHES} matches are returned; narrow the search with path or glob
if the results are truncated.

Args:
    pattern:       Python regular expression (e.g. "def \\w+_loader", "TODO").
    path:          File or directory to search, relative to the workspace root.
                   Defaults to the whole workspace.
    glob:          Only search files whose name matches this pattern (e.g. "*.py").
    ignore_case:   Match case-insensitively. Defaults to false.
    summary:       3-4 word status label (e.g. "Searching for loader").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me find where the data is loaded.").\
"""
    args_schema: type[BaseModel] = CallArgs

    workspace_path: Path | None

    @override
    async def _arun(
        self,
        pattern: str,
        summary: str,
        communication: str | None = None,
        path: str = ".",
        glob: str | None = None,
        ignore_case: bool = False,
        **kwargs: Any,
    ) -> str:
        if self.workspace_path is None:
            return "No active workspace."
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            return f"Invalid pattern: {exc}"
        root = self.workspace_path.resolve()
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            return f"'{path}' is outside the workspace."
        if not target.exists():
            return f"'{path}' not found."
        return await asyncio.to_thread(_grep, root, target, regex, glob)


def _grep(root: Path, target: Path, regex: re.Pattern[str], glob: str | None) -> str:
    files = [target] if target.is_file() else sorted(target.rglob("*"))
    matches: list[str] = []
    for file in files:
        relative = file.relative_to(root)
        if any(part.startswith(".") for part in relative.parts) or not file.is_file():
            continue
        if glob is not None and not fnmatch.fnmatch(file.name, glob):
            continue
        try:
            if file.stat().st_size > _GREP_MAX_FILE_BYTES:
                continue
            content = file.read_bytes()
        except OSError:
            continue
        if b"\x00" in content:
            continue
        text = content.decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                if len(matches) == _GREP_MAX_MATCHES:
                    matches.append(
                        f"(truncated at {_GREP_MAX_MATCHES} matches; narrow path or glob)"
                    )
                    return "\n".join(matches)
                matches.append(f"{relative}:{number}: {line[:_GREP_MAX_LINE_CHARS]}")
    return "\n".join(matches) if matches else "No matches found."


def create_workspace_tools(workspace_path: Path | None) -> list[BaseTool]:
    """Return workspace tools bound to *workspace_path*."""
    return [
        ListWorkspaceFilesTool(workspace_path=workspace_path),
        GrepTool(workspace_path=workspace_path),
    ]
