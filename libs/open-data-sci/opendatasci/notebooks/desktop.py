"""Notebooks kept as ``.ipynb`` files in the workspace, run in the desktop sandbox."""

import os
from pathlib import Path
from typing import override

import nbformat
from nbformat import NotebookNode

from opendatasci.notebooks.base import BaseIPythonNotebookManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseStatefulSandbox
from opendatasci.sandbox.desktop_ipython_sandbox import DesktopIPythonSandbox
from opendatasci.sandbox.desktop_sandbox import sandbox_python
from opendatasci.workspace.base import NOTEBOOKS_PATH


class DesktopIPythonNotebookManager(BaseIPythonNotebookManager):
    """Notebooks in the workspace's ``opendatasci/notebooks/`` folder, which Jupyter,
    VS Code and other editors open as they are.

    Each notebook's cells run in its own :class:`DesktopIPythonSandbox`, in the
    workspace and offline.

    Args:
        workspace_path: The workspace the notebooks belong to.
        timeout: Seconds a cell may run before it is interrupted.
        python_env: The Python environment cells run with, which needs
            ``ipython``; they get the GPU/NPU (Linux) when it has a deep
            learning framework. ``None`` uses the host's own interpreter.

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
    ) -> None:
        super().__init__()
        self._workspace_path = workspace_path
        self._folder = workspace_path / NOTEBOOKS_PATH
        self._timeout = timeout
        self._python_env = python_env

    @override
    async def list_notebooks(self) -> list[str]:
        return sorted(path.name for path in self._folder.glob("*.ipynb") if path.is_file())

    @override
    async def _load(self, name: str) -> NotebookNode:
        path = self._folder / name
        if not path.is_file():
            raise FileNotFoundError(f"No notebook {name!r}.")
        notebook: NotebookNode = nbformat.read(path, as_version=4)
        return notebook

    @override
    async def _save(self, name: str, notebook: NotebookNode) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        # Written aside then moved in, so a crash never leaves half a notebook.
        partial = self._folder / f".{name}.partial"
        nbformat.write(notebook, partial)
        os.replace(partial, self._folder / name)

    @override
    def _new_kernel(self, name: str) -> BaseStatefulSandbox:
        python_executable, expose_accelerators = sandbox_python(self._python_env)
        return DesktopIPythonSandbox(
            self._workspace_path,
            timeout=self._timeout,
            python_executable=python_executable,
            expose_accelerators=expose_accelerators,
        )
