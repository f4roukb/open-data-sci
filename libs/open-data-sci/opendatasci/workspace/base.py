"""Abstract base class for workspace containers."""

from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel

OPENDATASCI_DIRNAME = ".opendatasci"
"""Workspace folder holding OpenDataSci's internal state, hidden from the agent."""

OUTPUTS_DIRNAME = "opendatasci"
"""Visible workspace folder for what the agent makes, which the user can browse."""
ARTIFACTS_PATH = PurePosixPath(OUTPUTS_DIRNAME, "artifacts")
"""Workspace-relative folder for outputs that are costly to reproduce."""
NOTEBOOKS_PATH = PurePosixPath(OUTPUTS_DIRNAME, "notebooks")
"""Workspace-relative folder for the agent's notebooks."""


class WorkspaceConflictError(Exception):
    """A conditional write found the file in a different state than expected."""


class WorkspaceFile(FrozenStrictBaseModel):
    """A file's content and the version it was read at.

    Attributes:
        content: The file's bytes.
        version: Opaque token that changes whenever the content changes.
    """

    content: bytes
    version: str


class BaseWorkspace(ABC):
    """The folder of data an agent works in, wherever it is kept.

    File paths are relative to the workspace root. Implementations refuse
    (``PermissionError``) paths outside the workspace and in its internal
    ``.opendatasci/`` folder, except what an implementation lets agents edit
    there (``DesktopWorkspace`` allows its ``skills/`` folder).
    """

    @abstractmethod
    def get_reference(self) -> str:
        """Where the workspace is, for the sandbox to find it: a directory's
        absolute path, or a URI such as ``s3://bucket/prefix/``."""
        ...

    @property
    def local_directory(self) -> Path | None:
        """The workspace's directory on this machine, if it is one; ``None`` by default.

        Tools that work on local files (listing the workspace,
        profiling datasets) are offered only for a workspace with a local directory.
        """
        return None

    @abstractmethod
    async def read_file(self, path: str) -> WorkspaceFile:
        """Return the file at *path* with its current version.

        Args:
            path: The file, relative to the workspace.

        Raises:
            FileNotFoundError: if there is no file at *path*.
            PermissionError: if *path* is outside what the agent may access.
        """
        ...

    @abstractmethod
    async def get_version(self, path: str) -> str:
        """Return the current version of the file or directory at *path*.

        For a file this equals ``read_file(path).version``; for a directory it
        changes whenever any file within changes. Stores use it to key what
        they know about a dataset to the dataset's content.

        Args:
            path: The file or directory, relative to the workspace.

        Raises:
            FileNotFoundError: if nothing exists at *path*.
            PermissionError: if *path* is outside what the agent may access.
        """
        ...

    @abstractmethod
    async def write_file(self, path: str, content: bytes, *, expected_version: str | None) -> str:
        """Write *content* to *path* only if the file is at the expected version.

        The check and the write are atomic, even across processes.

        Args:
            path: The file, relative to the workspace.
            content: Its new content.
            expected_version: The version it replaces. ``None``: the file must
                not exist yet.

        Returns:
            The new version.

        Raises:
            WorkspaceConflictError: if the file is not in the expected state.
            PermissionError: if *path* is outside what the agent may access.
        """
        ...
