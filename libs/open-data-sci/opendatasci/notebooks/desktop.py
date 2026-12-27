"""Notebooks kept as ``.ipynb`` files in the workspace, run in the desktop sandbox."""

import asyncio
from pathlib import Path
from typing import Sequence, override

import nbformat
from nbformat import NotebookNode

from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.notebooks.base import BaseNotebookManager, NotebookChangedError
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseStatefulSandbox
from opendatasci.sandbox.desktop import DesktopIPythonSandbox, sandbox_python
from opendatasci.workspace.base import NOTEBOOKS_PATH, WorkspaceConflictError
from opendatasci.workspace.desktop import DesktopWorkspace

__all__ = ["DesktopIPythonNotebookManager"]


class DesktopIPythonNotebookManager(BaseNotebookManager):
    """Notebooks in the workspace's ``opendatasci/notebooks/`` folder, which Jupyter,
    VS Code and other editors open as they are.

    Each notebook's cells run in its own :class:`DesktopIPythonSandbox`, in the
    workspace, reaching only the allowed domains. Notebooks are saved with the workspace's conditional
    writes (:meth:`DesktopWorkspace.write_file`), under the same lock as the
    agents' file tools.

    Args:
        workspace_path: The workspace the notebooks belong to.
        timeout: Seconds a cell may run before it is interrupted.
        python_env: The Python environment cells run with, which needs
            ``ipython``. ``None`` uses the host's own interpreter.
        allowed_domains: Domains cells may reach (see
            :class:`~opendatasci.sandbox.desktop.DesktopSandboxPolicy`).
        gpu_access: Give cells the machine's GPU/NPU (Linux and macOS).
        session_temp_dir: The session's temp folder, whose tool results cells
            may read. ``None`` gives each kernel a folder of its own.
        operating_system: This machine's, e.g. the config's ``operating_system``.

    Raises:
        PythonEnvSetupError: When a cell first runs, if *python_env* is not
            set up.
    """

    def __init__(
        self,
        workspace_path: Path,
        *,
        timeout: float | None = None,
        python_env: BasePythonEnv | None = None,
        allowed_domains: Sequence[str] = (),
        gpu_access: bool = True,
        session_temp_dir: Path | None = None,
        operating_system: OperatingSystem | None,
    ) -> None:
        super().__init__()
        self._session_temp_dir = session_temp_dir
        self._operating_system = operating_system
        self._allowed_domains = list(allowed_domains)
        self._gpu_access = gpu_access
        self._workspace_path = workspace_path
        self._folder = workspace_path / NOTEBOOKS_PATH
        self._workspace = DesktopWorkspace(workspace_path)
        self._timeout = timeout
        self._python_env = python_env

    @override
    async def list_notebooks(self) -> list[str]:
        return await asyncio.to_thread(self._list_notebooks)

    def _list_notebooks(self) -> list[str]:
        return sorted(path.name for path in self._folder.glob("*.ipynb") if path.is_file())

    @override
    async def _load(self, name: str) -> tuple[NotebookNode, str]:
        try:
            file = await self._workspace.read_file(str(NOTEBOOKS_PATH / name))
        except FileNotFoundError:
            raise FileNotFoundError(f"No notebook {name!r}.") from None
        notebook: NotebookNode = nbformat.reads(file.content.decode("utf-8"), as_version=4)
        return notebook, file.version

    @override
    async def _save(
        self, name: str, notebook: NotebookNode, *, expected_version: str | None
    ) -> None:
        content = nbformat.writes(notebook) + "\n"  # as nbformat.write ends the file
        try:
            await self._workspace.write_file(
                str(NOTEBOOKS_PATH / name),
                content.encode("utf-8"),
                expected_version=expected_version,
            )
        except WorkspaceConflictError as exc:
            raise NotebookChangedError(f"{name} has changed.") from exc

    @override
    async def _new_kernel(self, name: str) -> BaseStatefulSandbox:
        python_executable = await sandbox_python(self._python_env)
        return DesktopIPythonSandbox(
            self._workspace_path,
            timeout=self._timeout,
            python_executable=python_executable,
            gpu_access=self._gpu_access,
            allowed_domains=self._allowed_domains,
            session_temp_dir=self._session_temp_dir,
            operating_system=self._operating_system,
        )
