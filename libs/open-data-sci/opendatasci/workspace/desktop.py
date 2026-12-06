"""DesktopWorkspace — filesystem-backed workspace container."""

import asyncio
import fcntl
import os
import tempfile
from pathlib import Path
from typing import override

import xxhash

from opendatasci._utils.hash_utils import hash_path
from opendatasci.workspace.base import (
    OPENDATASCI_DIRNAME,
    BaseWorkspace,
    WorkspaceConflictError,
    WorkspaceFile,
)

_WRITE_LOCK_FILE = "workspace.lock"
WORKSPACE_SKILLS_DIRNAME = "skills"
"""Folder of ``.opendatasci/`` holding the workspace's own skills, which agents may edit."""

# The process umask, read once at import: reading it means setting it, which
# is not thread-safe once writes run in worker threads.
_UMASK = os.umask(0)
os.umask(_UMASK)


def _version(content: bytes) -> str:
    # Same digest as hash_file(), which get_version() streams large files through.
    return xxhash.xxh3_128_hexdigest(content)


class DesktopWorkspace(BaseWorkspace):
    """Workspace backed by a directory on the desktop's filesystem.

    Pass a directory to treat the whole directory as the workspace, or pass a
    single file to treat its parent directory as the workspace.

    A file's version is a hash of its content. Conditional writes hold an
    exclusive lock on ``.opendatasci/workspace.lock`` while they check and
    replace the file, so concurrent writers — other agents in this or another
    process — cannot both pass the check.
    """

    def __init__(
        self,
        path: str | Path,
    ) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")
        self._directory: Path = (p.parent if p.is_file() else p).resolve()

    @override
    def get_reference(self) -> str:
        return str(self._directory)

    @override
    async def read_file(self, path: str) -> WorkspaceFile:
        file = self._resolve(path)
        content = await asyncio.to_thread(file.read_bytes)
        return WorkspaceFile(content=content, version=_version(content))

    @override
    async def get_version(self, path: str) -> str:
        target = self._resolve(path)
        if not target.exists():
            raise FileNotFoundError(f"'{path}' not found.")
        return await hash_path(target)

    @override
    async def write_file(self, path: str, content: bytes, *, expected_version: str | None) -> str:
        file = self._resolve(path)
        return await asyncio.to_thread(self._write_if_unchanged, file, content, expected_version)

    def _resolve(self, path: str) -> Path:
        file = (self._directory / path).resolve()
        if not file.is_relative_to(self._directory):
            raise PermissionError(f"'{path}' is outside the workspace.")
        parts = file.relative_to(self._directory).parts
        # Files inside .opendatasci/skills/ are skills the agent may author;
        # the rest of .opendatasci/ is internal.
        is_skill_file = parts[1:2] == (WORKSPACE_SKILLS_DIRNAME,) and len(parts) > 2
        if parts[:1] == (OPENDATASCI_DIRNAME,) and not is_skill_file:
            raise PermissionError(f"'{path}' is internal OpenDataSci state.")
        return file

    def _write_if_unchanged(self, file: Path, content: bytes, expected_version: str | None) -> str:
        state_dir = self._directory / OPENDATASCI_DIRNAME
        state_dir.mkdir(exist_ok=True)
        with open(state_dir / _WRITE_LOCK_FILE, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                current = _version(file.read_bytes()) if file.exists() else None
                if current != expected_version:
                    raise WorkspaceConflictError(
                        f"'{file.relative_to(self._directory)}' has changed."
                    )
                _replace_atomically(file, content)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        return _version(content)


def _replace_atomically(file: Path, content: bytes) -> None:
    """Write *content* to *file* via a temp file, keeping the file's permissions."""
    file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=file.parent, prefix=f".{file.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        mode = file.stat().st_mode & 0o7777 if file.exists() else 0o666 & ~_UMASK
        os.chmod(tmp, mode)
        os.replace(tmp, file)
    except BaseException:
        os.unlink(tmp)
        raise
