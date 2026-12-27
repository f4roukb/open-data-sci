"""The interface to a cloud project's notebooks."""

from abc import ABC, abstractmethod
from datetime import datetime
from enum import StrEnum

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel


class RemoteNotebookError(Exception):
    """The service refused or failed a request; the message says why."""


class RemoteNotebook(FrozenStrictBaseModel):
    """A notebook of the project."""

    notebook_id: str
    name: str
    updated_at: datetime | None = None


class RemoteRunStatus(StrEnum):
    """Where a run is at; the last three are final."""

    QUEUED = "QUEUED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"

    @property
    def is_final(self) -> bool:
        return self in (self.STOPPED, self.SUCCEEDED, self.FAILED)


class CellRecord(FrozenStrictBaseModel):
    """What a code cell gave: *text* is what it printed, then its last value."""

    cell: int
    text: str = ""
    error: str | None = None


class RemoteRun(FrozenStrictBaseModel):
    """A run as last seen, with the code cells that finished so far."""

    run_id: str
    notebook_id: str
    status: RemoteRunStatus
    error: str | None = None
    cells: list[CellRecord] = []


class BaseRemoteNotebookManager(ABC):
    """The notebooks of one project of a cloud service, which runs them on its machines.

    Unlike a :class:`~opendatasci.notebooks.base.BaseNotebookManager`, it works on
    whole notebooks: cells are edited and run one by one only in the workspace.

    Methods raise :class:`RemoteNotebookError` when the service can't be reached
    or refuses.
    """

    @property
    @abstractmethod
    def project(self) -> str:
        """The service and project, as shown to the user who approves a run."""

    @abstractmethod
    async def list_notebooks(self) -> list[RemoteNotebook]:
        """The project's notebooks, the last changed first."""

    @abstractmethod
    async def upload_notebook(self, name: str, notebook: bytes) -> RemoteNotebook:
        """Add *notebook* (``.ipynb`` content, saved outputs included) to the project
        as a new one called *name*, without running it."""

    @abstractmethod
    async def download_notebook(self, notebook_id: str) -> bytes:
        """The ``.ipynb`` content of the project's notebook *notebook_id*."""

    @abstractmethod
    async def start_run(
        self, name: str, notebook: bytes, *, instance_type: str | None, timeout_minutes: int
    ) -> RemoteRun:
        """Add *notebook* (``.ipynb`` content) to the project as *name* and start running it.

        Args:
            name: The new notebook's name in the project.
            notebook: The notebook; its saved outputs are left out.
            instance_type: The machine; ``None`` uses the service's default.
            timeout_minutes: When the service stops the run.
        """

    @abstractmethod
    async def get_run(self, run_id: str) -> RemoteRun:
        """The run *run_id*, one :meth:`start_run` started, as it is now."""

    @abstractmethod
    async def stop_run(self, run_id: str) -> None:
        """Ask the service to stop *run_id*, one :meth:`start_run` started."""
