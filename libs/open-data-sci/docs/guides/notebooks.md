# Notebooks

Ask the agent for a notebook, and it writes one and runs it, cell by cell. You find it in the workspace's `opendatasci/notebooks/` folder, as an ordinary `.ipynb` file with its outputs. Open it in Jupyter or VS Code.

```python
from opendatasci import Agent, Invocation


async def explore(agent: Agent) -> None:
    message = "Explore this dataset in a notebook."
    async for event in agent.astream(Invocation.from_text(message)):
        ...
```

The agent does this in [notebook mode](tools.md#modes), which it enters by itself. Desktop agents have it.

- **Variables stay between cells,** as in Jupyter. Each notebook has its own Python process, which stops when the agent closes.
- **You can edit at the same time.** The agent keeps your changes, and reads a cell again if you changed it.
- **The [sandbox limits](sandbox-limits.md) apply** to cells as they do to commands.
- **A cell that runs too long is interrupted,** after 30 minutes unless you change [`notebook_cell_timeout`](settings.md#desktop). Its variables are kept.

## Work with notebooks from your code

`DesktopIPythonNotebookManager` is what the agent uses. You can write and run notebooks with it too:

```python
from pathlib import Path
from typing import Any

from opendatasci import OpenDataSciConfig
from opendatasci.notebooks.desktop import DesktopIPythonNotebookManager


async def count_rows(workspace: Path) -> list[dict[str, Any]]:
    """Write a cell in the notebook ``counts``, run it, and return its outputs."""
    operating_system = OpenDataSciConfig().operating_system
    async with DesktopIPythonNotebookManager(
        workspace, operating_system=operating_system
    ) as notebooks:
        cell_id = await notebooks.edit_cell(
            "counts", "len(open('sales.csv').readlines())"
        )
        cell = await notebooks.run_cell("counts", cell_id)
        return cell.outputs
```

Cells and outputs are in the [notebook format](https://nbformat.readthedocs.io/en/latest/format_description.html), version 4.

This runs cells with your own interpreter, which needs `ipython`. To run them with the agent's libraries, pass its [`python_env`](python-environment.md).

To avoid overwriting someone's edit, pass the source you last saw as `expected_source`. If the cell has changed, you get `CellChangedError`.

## Keep notebooks somewhere else

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) has notebook mode if you give it a `notebook_manager`. To keep notebooks elsewhere, or run them elsewhere, subclass `BaseNotebookManager`:

```python
from nbformat import NotebookNode

from opendatasci.notebooks import BaseNotebookManager
from opendatasci.sandbox import BaseStatefulSandbox


class MyNotebookManager(BaseNotebookManager):
    async def list_notebooks(self) -> list[str]: ...

    async def _load(self, name: str) -> tuple[NotebookNode, str]:
        """The notebook and its version, or FileNotFoundError."""
        ...

    async def _save(
        self, name: str, notebook: NotebookNode, *, expected_version: str | None
    ) -> None:
        """Save it, or raise NotebookChangedError if its version changed."""
        ...

    async def _new_kernel(self, name: str) -> BaseStatefulSandbox:
        """Where the notebook's cells run."""
        ...
```

These four methods are all it needs: editing and running cells are built on them. `_save` must check the version and write in one step. For kernels, see [Keep variables between runs](sandbox.md#keep-variables-between-runs).

## Reference

::: opendatasci.notebooks.BaseNotebookManager

::: opendatasci.notebooks.desktop.DesktopIPythonNotebookManager
    options:
      members: false

::: opendatasci.notebooks.CellChangedError

::: opendatasci.notebooks.NotebookChangedError
