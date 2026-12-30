"""File tools: read_file, edit_file, write_file, view_image and grep.

An agent may only change an existing file it has read with ``read_file``
since the file last changed. Each agent's tools remember the version of every
file they read or wrote; ``edit_file`` and ``write_file`` refuse when the file
no longer matches it — another agent or the user changed it in between. The
check and the write happen atomically in the workspace
(:meth:`~opendatasci.workspace.base.BaseWorkspace.write_file`), so two agents
can never both overwrite the same version.
"""

import asyncio
import fnmatch
import os
import re
from pathlib import Path
from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel

from opendatasci._utils.image_utils import image_block
from opendatasci.memory.messages import ToolOutputMessage
from opendatasci.tools.base import OpenDataSciBaseTool, ToolOutputQueue
from opendatasci.workspace.base import BaseWorkspace, WorkspaceConflictError

_MAX_READ_BYTES = 10 * 1024 * 1024
_DEFAULT_LINE_LIMIT = 100


class _ReadVersions:
    """The version of each file as one agent last read or wrote it."""

    def __init__(self) -> None:
        self._by_path: dict[str, str] = {}

    def get(self, path: str) -> str | None:
        return self._by_path.get(os.path.normpath(path))

    def set(self, path: str, version: str) -> None:
        self._by_path[os.path.normpath(path)] = version


def _in_dirs(path: str, dirs: tuple[Path, ...]) -> Path | None:
    """The absolute *path* resolved, if it is in one of *dirs*."""
    if not os.path.isabs(path):
        return None
    file = Path(path).resolve()
    return file if any(file.is_relative_to(folder.resolve()) for folder in dirs) else None


def _error(path: str, exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return f"File '{path}' not found."
    if isinstance(exc, IsADirectoryError):
        return f"'{path}' is a directory."
    if isinstance(exc, PermissionError):
        return str(exc)
    raise exc


class _FileTool(OpenDataSciBaseTool):
    workspace: BaseWorkspace
    read_versions: _ReadVersions
    agent_messaging: bool = False

    def _stale(self, path: str) -> str:
        message = (
            f"'{path}' has changed since you last read it — another agent or the user may "
            "be modifying it. Read it again with read_file before changing it."
        )
        if self.agent_messaging:
            message += (
                " If this keeps happening, call list_agents and use message_agent to "
                "coordinate with the agent working on it — e.g. ask it to message you "
                "when it is done with the file."
            )
        return message

    @staticmethod
    def _not_read(path: str) -> str:
        return f"Read '{path}' with read_file before changing it."


class ReadFileTool(_FileTool):
    """Read a text file from the workspace."""

    class CallArgs(BaseModel):
        path: str
        summary: str
        communication: str | None = None
        offset: int = 1
        limit: int = _DEFAULT_LINE_LIMIT

    TOOL_NAME: ClassVar[str] = "read_file"
    name: str = TOOL_NAME
    description: str = f"""\
Read a text file from the workspace, with line numbers.

Read a file before changing it with edit_file or write_file: they refuse to
change a file you have not read since it last changed. Line numbers are for
reference only — they are not part of the file.

It also reads, by the absolute path they returned, the files other tools saved
outside the workspace (e.g. fetch_url's results); those can't be changed.

For data files (CSV, Parquet, Excel, ...) and anything large or binary, use
execute instead.

Args:
    path:          File path, relative to the workspace root, or a tool result's absolute path.
    offset:        First line to return (1-based). Defaults to 1.
    limit:         Maximum number of lines to return. Defaults to {_DEFAULT_LINE_LIMIT}.
    summary:       3-4 word status label (e.g. "Reading train script").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me look at the training script.").\
"""
    args_schema: type[BaseModel] = CallArgs

    # Folders outside the workspace whose files may be read (not changed) by
    # absolute path: where other tools save their results.
    readable_dirs: tuple[Path, ...] = ()

    @override
    async def _arun(
        self,
        path: str,
        summary: str,
        communication: str | None = None,
        offset: int = 1,
        limit: int = _DEFAULT_LINE_LIMIT,
        **kwargs: Any,
    ) -> str:
        version: str | None = None
        try:
            if (outside := _in_dirs(path, self.readable_dirs)) is not None:
                content = await asyncio.to_thread(outside.read_bytes)
            else:
                file = await self.workspace.read_file(path)
                content, version = file.content, file.version
        except OSError as exc:
            raise ToolException(_error(path, exc)) from exc
        if len(content) > _MAX_READ_BYTES:
            return f"'{path}' is too large for read_file; use execute."
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return f"'{path}' is not a text file; use execute to inspect it."
        if version is not None:  # only workspace files can be changed afterwards
            self.read_versions.set(path, version)

        lines = text.splitlines()
        if not lines:
            return f"'{path}' is empty."
        start = max(offset, 1)
        shown = lines[start - 1 : start - 1 + max(limit, 0)]
        body = "\n".join(f"{n:>6}\t{line}" for n, line in enumerate(shown, start))
        if len(shown) == len(lines):
            return body
        end = start + len(shown) - 1
        return f"{body}\n\n(lines {start}-{end} of {len(lines)}; pass offset to read more)"


class EditFileTool(_FileTool):
    """Replace exact text in a workspace file you have read."""

    class CallArgs(BaseModel):
        path: str
        old_text: str
        new_text: str
        summary: str
        communication: str | None = None
        replace_all: bool = False

    TOOL_NAME: ClassVar[str] = "edit_file"
    name: str = TOOL_NAME
    description: str = """\
Replace exact text in a text file of the workspace.

You must have read the file with read_file since it last changed; otherwise
the edit is refused and you must read it again. A refusal means another agent
or the user changed the file after you read it.

Args:
    path:          File path, relative to the workspace root.
    old_text:      Exact text to replace (without read_file's line numbers).
                   Must occur exactly once unless replace_all is true; include
                   surrounding lines to make it unique.
    new_text:      Replacement text.
    replace_all:   Replace every occurrence of old_text. Defaults to false.
    summary:       3-4 word status label (e.g. "Fixing loader path").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me fix the data path in the loader.").\
"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _arun(
        self,
        path: str,
        old_text: str,
        new_text: str,
        summary: str,
        communication: str | None = None,
        replace_all: bool = False,
        **kwargs: Any,
    ) -> str:
        known = self.read_versions.get(path)
        if known is None:
            return self._not_read(path)
        try:
            file = await self.workspace.read_file(path)
        except OSError as exc:
            raise ToolException(_error(path, exc)) from exc
        if file.version != known:
            return self._stale(path)

        text = file.content.decode("utf-8")
        count = text.count(old_text) if old_text else 0
        if count == 0:
            return f"old_text not found in '{path}'. Nothing was changed."
        if count > 1 and not replace_all:
            return (
                f"old_text occurs {count} times in '{path}'. Include more surrounding text "
                "to make it unique, or set replace_all. Nothing was changed."
            )
        updated = text.replace(old_text, new_text)
        try:
            version = await self.workspace.write_file(
                path, updated.encode("utf-8"), expected_version=known
            )
        except WorkspaceConflictError:
            return self._stale(path)
        self.read_versions.set(path, version)
        return f"Edited '{path}'."


class WriteFileTool(_FileTool):
    """Create a workspace file, or overwrite one you have read."""

    class CallArgs(BaseModel):
        path: str
        content: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "write_file"
    name: str = TOOL_NAME
    description: str = """\
Create a text file in the workspace, or overwrite one you have read.

Overwriting requires having read the file with read_file since it last
changed, as for edit_file. Prefer edit_file for changes to an existing file.

Args:
    path:          File path, relative to the workspace root. Missing parent
                   directories are created.
    content:       The full file content.
    summary:       3-4 word status label (e.g. "Writing report").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me write up the findings.").\
"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _arun(
        self, path: str, content: str, summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        try:
            current = (await self.workspace.read_file(path)).version
        except FileNotFoundError:
            current = None
        except OSError as exc:
            raise ToolException(_error(path, exc)) from exc
        if current is not None:
            known = self.read_versions.get(path)
            if known is None:
                return self._not_read(path)
            if known != current:
                return self._stale(path)
        try:
            version = await self.workspace.write_file(
                path, content.encode("utf-8"), expected_version=current
            )
        except WorkspaceConflictError:
            return self._stale(path)
        self.read_versions.set(path, version)
        return f"Wrote '{path}'."


_GREP_MAX_MATCHES = 200
_GREP_MAX_LINE_CHARS = 300
_GREP_MAX_FILE_BYTES = 10 * 1024 * 1024


class ViewImageTool(OpenDataSciBaseTool):
    """Show the model an image file."""

    class CallArgs(BaseModel):
        path: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "view_image"
    name: str = TOOL_NAME
    description: str = """\
Look at an image file (PNG, JPEG, WebP, GIF, TIFF, ...): a chart you saved, or an
image among the user's files. You see it in the next message.

Look at the charts you make before you rely on them or hand them over: check
that they show what you expect (shape, outliers, scale) and are readable
(labels, legend, overlaps). For exact values, compute them instead of reading
them off a chart. Large images are scaled down: crop one with execute to see
details. SVG and PDF files can't be viewed: save the chart as PNG.

Args:
    path:          File path, relative to the workspace root, or the absolute path
                   fetch_url saved an image to.
    summary:       3-4 word status label (e.g. "Checking residual plot").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "The model is fitted; let me check its residuals.").\
"""
    args_schema: type[BaseModel] = CallArgs

    workspace: BaseWorkspace
    tool_outputs: ToolOutputQueue
    # As in ReadFileTool.
    readable_dirs: tuple[Path, ...] = ()

    @override
    async def _arun(
        self, path: str, summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        try:
            if (outside := _in_dirs(path, self.readable_dirs)) is not None:
                content = await asyncio.to_thread(outside.read_bytes)
            else:
                content = (await self.workspace.read_file(path)).content
        except OSError as exc:
            raise ToolException(_error(path, exc)) from exc
        try:
            image = await asyncio.to_thread(image_block, content)
        except ValueError:
            return f"'{path}' is not an image that can be viewed; use execute to inspect it."
        await self.tool_outputs.put(
            ToolOutputMessage(content=[{"type": "text", "text": f"Image {path}"}, image])
        )
        return f"You see '{path}' in the next message."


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
        return await asyncio.to_thread(_grep_workspace, self.workspace_path, path, regex, glob)


def _grep_workspace(workspace: Path, path: str, regex: re.Pattern[str], glob: str | None) -> str:
    root = workspace.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        return f"'{path}' is outside the workspace."
    if not target.exists():
        return f"'{path}' not found."
    return _grep(root, target, regex, glob)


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


def create_file_tools(
    workspace: BaseWorkspace, *, agent_messaging: bool, readable_dirs: tuple[Path, ...] = ()
) -> list[BaseTool]:
    """Return one agent's ``read_file``, ``edit_file`` and ``write_file`` tools.

    ``read_file`` may also read the files in *readable_dirs*, outside the
    workspace, by absolute path: where tools such as ``fetch_url`` save results.

    The tools share what this agent has read, so each agent — the main agent
    and every worker — needs its own set. *agent_messaging* adds guidance to
    coordinate through ``list_agents`` / ``message_agent`` when a file keeps
    changing under the agent.
    """
    shared: dict[str, Any] = {
        "workspace": workspace,
        "read_versions": _ReadVersions(),
        "agent_messaging": agent_messaging,
    }
    return [
        ReadFileTool(**shared, readable_dirs=readable_dirs),
        EditFileTool(**shared),
        WriteFileTool(**shared),
    ]
