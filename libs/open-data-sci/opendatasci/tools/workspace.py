"""Workspace navigation tools: list the files of a desktop workspace."""

import asyncio
from pathlib import Path
from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool, ToolException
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
        return await asyncio.to_thread(_list_files, path)


def _list_files(path: Path) -> str:
    """The workspace's files and folders, hidden ones excepted, with sizes."""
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
        raise ToolException(f"Error listing workspace files: {type(exc).__name__}: {exc}") from exc


def create_workspace_tools(workspace_path: Path | None) -> list[BaseTool]:
    """Return workspace tools bound to *workspace_path*."""
    return [
        ListWorkspaceFilesTool(workspace_path=workspace_path),
    ]
