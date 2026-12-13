"""Notebooks the agent writes and runs, cell by cell, each in its own kernel."""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Literal, Self

import nbformat
from nbformat import NotebookNode

from opendatasci.sandbox.base import BaseStatefulSandbox

CellType = Literal["code", "markdown"]

_SUFFIX = ".ipynb"


def notebook_name(name: str) -> str:
    """*name* as a notebook's file name: ``churn`` → ``churn.ipynb``.

    Raises:
        ValueError: If *name* is not a plain file name (``../x``, ``a/b``,
            ``.hidden``, empty), so notebooks stay where they are kept.
    """
    if not name or name.startswith(".") or "/" in name or "\\" in name:
        raise ValueError(f"Invalid notebook name {name!r}: use a plain file name, like 'churn'.")
    return name if name.endswith(_SUFFIX) else name + _SUFFIX


def _index(notebook: NotebookNode, cell_id: str) -> int:
    for index, cell in enumerate(notebook.cells):
        if cell.id == cell_id:
            return index
    raise KeyError(f"No cell {cell_id!r} in this notebook.")


class BaseIPythonNotebookManager(ABC):
    """The agent's notebooks: `nbformat v4 <https://nbformat.readthedocs.io>`_
    files whose code cells run in one :class:`BaseStatefulSandbox` per notebook,
    so a cell sees the variables of the cells run before it.

    Subclasses say where notebooks are kept (:meth:`list_notebooks`,
    :meth:`_load`, :meth:`_save`) and where their code runs
    (:meth:`_new_kernel`). Notebook names are plain file names
    (:func:`notebook_name`). Use as an async context manager, which closes
    the kernels on exit.
    """

    def __init__(self) -> None:
        self._kernels: dict[str, BaseStatefulSandbox] = {}
        # Edits are read-modify-write of the whole file: one at a time.
        self._edit_lock = asyncio.Lock()

    @abstractmethod
    async def list_notebooks(self) -> list[str]:
        """The notebooks' names, sorted."""

    @abstractmethod
    async def _load(self, name: str) -> NotebookNode:
        """Notebook *name*; ``FileNotFoundError`` if there is none."""

    @abstractmethod
    async def _save(self, name: str, notebook: NotebookNode) -> None:
        """Store *notebook* as *name*, creating or replacing it."""

    @abstractmethod
    def _new_kernel(self, name: str) -> BaseStatefulSandbox:
        """A new kernel for notebook *name*'s code cells."""

    async def read_notebook(self, name: str) -> NotebookNode:
        """Notebook *name*.

        Raises:
            FileNotFoundError: If there is no such notebook.
        """
        return await self._load(notebook_name(name))

    async def read_cell(self, name: str, cell_id: str) -> NotebookNode:
        """Cell *cell_id* of notebook *name*.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
        """
        notebook = await self.read_notebook(name)
        cell: NotebookNode = notebook.cells[_index(notebook, cell_id)]
        return cell

    async def edit_cell(
        self,
        name: str,
        source: str,
        *,
        cell_id: str | None = None,
        cell_type: CellType = "code",
        after: str | None = None,
    ) -> str:
        """Replace cell *cell_id*'s source, or add a new cell after cell
        *after* (at the end by default), creating the notebook if needed.

        A replaced code cell loses its outputs, which no longer match it.

        Returns:
            The cell's id.

        Raises:
            KeyError: If *cell_id* or *after* is not a cell of the notebook.
        """
        name = notebook_name(name)
        async with self._edit_lock:
            try:
                notebook = await self._load(name)
            except FileNotFoundError:
                notebook = nbformat.v4.new_notebook()
            if cell_id is not None:
                cell = notebook.cells[_index(notebook, cell_id)]
                cell.source = source
                if cell.cell_type == "code":
                    cell.outputs, cell.execution_count = [], None
            else:
                new = (
                    nbformat.v4.new_code_cell(source)
                    if cell_type == "code"
                    else nbformat.v4.new_markdown_cell(source)
                )
                position = len(notebook.cells) if after is None else _index(notebook, after) + 1
                notebook.cells.insert(position, new)
                cell_id = str(new.id)
            await self._save(name, notebook)
        return cell_id

    async def delete_cell(self, name: str, cell_id: str) -> None:
        """Remove cell *cell_id*.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
        """
        name = notebook_name(name)
        async with self._edit_lock:
            notebook = await self._load(name)
            del notebook.cells[_index(notebook, cell_id)]
            await self._save(name, notebook)

    async def move_cell(self, name: str, cell_id: str, *, after: str | None = None) -> None:
        """Move cell *cell_id* after cell *after*, or to the top by default.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* or *after* is not a cell of the notebook.
            ValueError: If *after* is *cell_id*.
        """
        if after == cell_id:
            raise ValueError(f"Cell {cell_id!r} can't move after itself.")
        name = notebook_name(name)
        async with self._edit_lock:
            notebook = await self._load(name)
            cell = notebook.cells.pop(_index(notebook, cell_id))
            position = 0 if after is None else _index(notebook, after) + 1
            notebook.cells.insert(position, cell)
            await self._save(name, notebook)

    async def clear_outputs(self, name: str, cell_id: str | None = None) -> None:
        """Clear code cell *cell_id*'s outputs and execution count, or every
        code cell's by default.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
            ValueError: If *cell_id* is not a code cell.
        """
        name = notebook_name(name)
        async with self._edit_lock:
            notebook = await self._load(name)
            if cell_id is None:
                cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
            else:
                cells = [notebook.cells[_index(notebook, cell_id)]]
                if cells[0].cell_type != "code":
                    raise ValueError(
                        f"Cell {cell_id!r} is a {cells[0].cell_type} cell: only code cells "
                        "have outputs."
                    )
            for cell in cells:
                cell.outputs, cell.execution_count = [], None
            await self._save(name, notebook)

    async def run_cell(self, name: str, cell_id: str) -> NotebookNode:
        """Run code cell *cell_id* in the notebook's kernel, started if needed,
        and save its outputs and execution count into the notebook.

        Edits made to other cells while it runs are kept.

        Returns:
            The cell, with its new outputs.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
            ValueError: If the cell is not a code cell.
        """
        name = notebook_name(name)
        cell = await self.read_cell(name, cell_id)
        if cell.cell_type != "code":
            raise ValueError(f"Cell {cell_id!r} is a {cell.cell_type} cell: only code cells run.")
        if name not in self._kernels:
            self._kernels[name] = self._new_kernel(name)
        result = await self._kernels[name].execute_python(cell.source)
        async with self._edit_lock:
            notebook = await self._load(name)
            ran: NotebookNode = notebook.cells[_index(notebook, cell_id)]
            ran.execution_count = result.execution_count
            ran.outputs = [nbformat.from_dict(output) for output in result.outputs]
            await self._save(name, notebook)
        return ran

    async def restart_kernel(self, name: str) -> None:
        """Restart notebook *name*'s kernel: its variables are lost."""
        kernel = self._kernels.get(notebook_name(name))
        if kernel is not None:
            await kernel.restart()

    async def close(self) -> None:
        """Stop every notebook's kernel."""
        kernels, self._kernels = self._kernels, {}
        for kernel in kernels.values():
            await kernel.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        await self.close()
