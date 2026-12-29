"""Notebooks the agent writes and runs, cell by cell, each in its own kernel."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal, Self, TypeVar

import nbformat
from nbformat import NotebookNode

from opendatasci.sandbox.base import BaseStatefulSandbox

CellType = Literal["code", "markdown"]

_SUFFIX = ".ipynb"

# So that Jupyter, VS Code and nbconvert know its language and pick a kernel.
_METADATA = {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
}

# How many times an edit starts over when someone else saves the notebook meanwhile.
_SAVE_ATTEMPTS = 5

_T = TypeVar("_T")


class NotebookChangedError(Exception):
    """A notebook was saved by someone else since it was loaded."""


class CellChangedError(Exception):
    """A cell's source is not the one the caller last saw: someone changed it."""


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


def _cell(notebook: NotebookNode, cell_id: str, expected_source: str | None) -> NotebookNode:
    cell: NotebookNode = notebook.cells[_index(notebook, cell_id)]
    if expected_source is not None and cell.source != expected_source:
        raise CellChangedError(f"Cell {cell_id!r} has changed.")
    return cell


class BaseNotebookManager(ABC):
    """The agent's notebooks: `nbformat v4 <https://nbformat.readthedocs.io>`_
    files whose code cells run in one :class:`BaseStatefulSandbox` per notebook,
    so a cell sees the variables of the cells run before it.

    Subclasses say where notebooks are kept (:meth:`list_notebooks`,
    :meth:`_load`, :meth:`_save`) and where their code runs
    (:meth:`_new_kernel`). Notebook names are plain file names
    (:func:`notebook_name`). Use as an async context manager, which closes
    the kernels on exit.

    Others (the user, other agents) may change a notebook at the same time.
    Every change is saved only if the notebook is still as it was loaded, and
    otherwise made again on the newer version, so theirs are kept. Callers
    pass the source they last saw of a cell they replace, delete or run, and
    get :class:`CellChangedError` if it changed since.
    """

    def __init__(self) -> None:
        self._kernels: dict[str, BaseStatefulSandbox] = {}

    @abstractmethod
    async def list_notebooks(self) -> list[str]:
        """The notebooks' names, sorted."""

    @abstractmethod
    async def _load(self, name: str) -> tuple[NotebookNode, str]:
        """Notebook *name* and its version, a token that changes whenever it is
        saved; ``FileNotFoundError`` if there is none."""

    @abstractmethod
    async def _save(
        self, name: str, notebook: NotebookNode, *, expected_version: str | None
    ) -> None:
        """Store *notebook* as *name*, only if its version is still
        *expected_version* (``None``: it must not exist yet). The check and the
        write are atomic.

        Raises:
            NotebookChangedError: If the notebook is not in the expected version.
        """

    @abstractmethod
    async def _new_kernel(self, name: str) -> BaseStatefulSandbox:
        """A new kernel for notebook *name*'s code cells."""

    async def _update(
        self, name: str, change: Callable[[NotebookNode], _T], *, create: bool = False
    ) -> _T:
        """Load notebook *name*, apply *change* to it and save it; start over
        when someone else saved it meanwhile. With *create*, a missing notebook
        starts empty.

        Returns:
            What *change* returned.
        """
        for _ in range(_SAVE_ATTEMPTS):
            expected: str | None
            try:
                notebook, expected = await self._load(name)
            except FileNotFoundError:
                if not create:
                    raise
                notebook, expected = nbformat.v4.new_notebook(metadata=_METADATA), None
            result = change(notebook)
            try:
                await self._save(name, notebook, expected_version=expected)
            except NotebookChangedError:
                continue
            return result
        raise NotebookChangedError(f"{name} kept changing while saving it: try again.")

    async def read_notebook(self, name: str) -> NotebookNode:
        """Notebook *name*.

        Raises:
            FileNotFoundError: If there is no such notebook.
        """
        notebook, _ = await self._load(notebook_name(name))
        return notebook

    async def read_cell(self, name: str, cell_id: str) -> NotebookNode:
        """Cell *cell_id* of notebook *name*.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
        """
        return _cell(await self.read_notebook(name), cell_id, None)

    async def edit_cell(
        self,
        name: str,
        source: str,
        *,
        cell_id: str | None = None,
        expected_source: str | None = None,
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
            CellChangedError: If cell *cell_id*'s source is not *expected_source*.
        """

        def change(notebook: NotebookNode) -> str:
            if cell_id is not None:
                cell = _cell(notebook, cell_id, expected_source)
                cell.source = source
                if cell.cell_type == "code":
                    cell.outputs, cell.execution_count = [], None
                return cell_id
            new = (
                nbformat.v4.new_code_cell(source)
                if cell_type == "code"
                else nbformat.v4.new_markdown_cell(source)
            )
            position = len(notebook.cells) if after is None else _index(notebook, after) + 1
            notebook.cells.insert(position, new)
            return str(new.id)

        return await self._update(notebook_name(name), change, create=True)

    async def delete_cell(
        self, name: str, cell_id: str, *, expected_source: str | None = None
    ) -> None:
        """Remove cell *cell_id*.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
            CellChangedError: If the cell's source is not *expected_source*.
        """

        def change(notebook: NotebookNode) -> None:
            notebook.cells.remove(_cell(notebook, cell_id, expected_source))

        await self._update(notebook_name(name), change)

    async def move_cell(self, name: str, cell_id: str, *, after: str | None = None) -> None:
        """Move cell *cell_id* after cell *after*, or to the top by default.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* or *after* is not a cell of the notebook.
            ValueError: If *after* is *cell_id*.
        """
        if after == cell_id:
            raise ValueError(f"Cell {cell_id!r} can't move after itself.")

        def change(notebook: NotebookNode) -> None:
            cell = notebook.cells.pop(_index(notebook, cell_id))
            position = 0 if after is None else _index(notebook, after) + 1
            notebook.cells.insert(position, cell)

        await self._update(notebook_name(name), change)

    async def set_cell_type(self, name: str, cell_id: str, cell_type: CellType) -> bool:
        """Make cell *cell_id* a *cell_type* cell, keeping its id, source and
        metadata. A code cell made markdown loses its outputs.

        Returns:
            Whether its type changed.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
        """

        def change(notebook: NotebookNode) -> bool:
            cell = _cell(notebook, cell_id, None)
            if cell.cell_type == cell_type:
                return False
            cell.cell_type = cell_type
            if cell_type == "code":
                cell.pop("attachments", None)
                cell.outputs, cell.execution_count = [], None
            else:
                cell.pop("outputs", None)
                cell.pop("execution_count", None)
            return True

        return await self._update(notebook_name(name), change)

    async def clear_outputs(self, name: str, cell_id: str | None = None) -> None:
        """Clear code cell *cell_id*'s outputs and execution count, or every
        code cell's by default.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
            ValueError: If *cell_id* is not a code cell.
        """

        def change(notebook: NotebookNode) -> None:
            if cell_id is None:
                cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
            else:
                cells = [_cell(notebook, cell_id, None)]
                if cells[0].cell_type != "code":
                    raise ValueError(
                        f"Cell {cell_id!r} is a {cells[0].cell_type} cell: only code cells "
                        "have outputs."
                    )
            for cell in cells:
                cell.outputs, cell.execution_count = [], None

        await self._update(notebook_name(name), change)

    async def run_cell(
        self, name: str, cell_id: str, *, expected_source: str | None = None
    ) -> NotebookNode:
        """Run code cell *cell_id* in the notebook's kernel, started if needed,
        and save its outputs and execution count into the notebook.

        Edits made to other cells while it runs are kept.

        Returns:
            The cell, with its new outputs.

        Raises:
            FileNotFoundError: If there is no such notebook.
            KeyError: If *cell_id* is not a cell of the notebook.
            ValueError: If the cell is not a code cell.
            CellChangedError: If the cell's source is not *expected_source*.
        """
        name = notebook_name(name)
        cell = _cell(await self.read_notebook(name), cell_id, expected_source)
        if cell.cell_type != "code":
            raise ValueError(f"Cell {cell_id!r} is a {cell.cell_type} cell: only code cells run.")
        if name not in self._kernels:
            self._kernels[name] = await self._new_kernel(name)
        result = await self._kernels[name].execute_python(cell.source)

        def save_outputs(notebook: NotebookNode) -> NotebookNode:
            ran = _cell(notebook, cell_id, None)
            ran.execution_count = result.execution_count
            ran.outputs = [nbformat.from_dict(output) for output in result.outputs]
            return ran

        return await self._update(name, save_outputs)

    async def interrupt_kernel(self, name: str) -> bool:
        """Interrupt the cell running in notebook *name*'s kernel (see
        :meth:`BaseStatefulSandbox.interrupt`): the variables are kept.

        Returns:
            Whether a cell was running.
        """
        kernel = self._kernels.get(notebook_name(name))
        return kernel is not None and await kernel.interrupt()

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
