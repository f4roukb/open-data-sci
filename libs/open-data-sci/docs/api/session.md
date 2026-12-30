# Sandbox & Execution

The **sandbox** is an isolated Python execution environment that the agent uses to run code. All data manipulation, model training, and chart generation happen inside the sandbox — your Python environment is never modified.

The default sandbox, `DesktopSandbox` (`opendatasci.sandbox.desktop`), is backed by Anthropic's Sandbox Runtime (SRT, the `sandbox-runtime` package), which runs each execution in an OS-level sandbox (bubblewrap on Linux, `sandbox-exec` on macOS) — no Docker required. **On Windows there is no sandbox**: code runs in plain subprocesses, as the user ([details](../get-started/installation.md#windows)). Each agent session gets its own sandbox instance. Every `execute_python()` call runs in a fresh interpreter — no Python-level state (variables, DataFrames, trained models) carries over from one call to the next, so code that depends on an earlier result must recompute or reload it. The workspace filesystem does persist across turns and is where durable outputs (files, artifacts) should be written.

## SandboxExecResult

Every code execution returns a `SandboxExecResult`:

```python
from opendatasci import SandboxExecResult

result: SandboxExecResult = await sandbox.execute_python("print(1 + 1)")

result.success  # bool — True if no exception was raised
result.stdout  # str  — captured stdout
result.output  # Any  — the return value of the last expression (if any)
result.error  # str | None — exception traceback on failure
result.code  # str  — the code that was executed
```

## Shell commands

The agent's `execute` tool runs any shell command through `sandbox.execute_command()`, Python included (`python3 -c "..."`, `python3 script.py`): `python3` is the sandbox's own interpreter. No command allowlist applies, because the sandbox itself limits what a command can reach. On the desktop, commands may read and write the workspace (except `.opendatasci/`, which is read-only), can't read common credential locations (a heuristic, see [Sandbox filesystem access](../guides/sandbox-limits.md#files-it-can-reach)), and reach only the allowed domains (see [What the sandbox allows](../guides/sandbox-limits.md#what-the-sandbox-allows)).

A sandbox may control its network per domain (`controls_network`): `disallowed_domains(domains)` says which of them code can't reach yet, and `allow_domains(domains)` opens them; the agent's `execute` calls it once the user approves. Each `SandboxExecResult` lists in `blocked_domains` the hosts the run tried but wasn't allowed. A sandbox that `can_expose_ports` runs `execute_command(command, expose_port=8501)` with a server the command starts reachable at `http://127.0.0.1:8501` on the user's machine while it runs.

```python
from opendatasci import OpenDataSciConfig
from opendatasci.sandbox.desktop import DesktopSandboxFactory

factory = DesktopSandboxFactory(
    allowed_domains=["github.com", "*.hf.co"],
    operating_system=OpenDataSciConfig().operating_system,
)
async with factory.create(workspace="/data/project") as sandbox:
    result = await sandbox.execute_command("curl -sI https://data.gov")
    print(result.blocked_domains)  # ['data.gov']
    await sandbox.allow_domains(["data.gov"])  # every desktop sandbox in the process
```

## Stateful sandbox

A `BaseStatefulSandbox` keeps its interpreter between calls, as a notebook's kernel does: variables, imports and loaded data stay until it is restarted. `interrupt()` stops the code running, as Jupyter's interrupt does, and keeps the state; `restart()` starts a new interpreter. `execute_python()` returns a `StatefulExecResult` with the execution count and the outputs as [nbformat v4](https://nbformat.readthedocs.io/en/latest/format_description.html#code-cell-outputs) dicts (`stream`, `display_data`, `execute_result`, `error`), so they can be saved into a `.ipynb` file as they are.

On the desktop, `DesktopIPythonSandbox` runs an IPython shell in the same OS sandbox as `DesktopSandbox`, with the same filesystem rules and allowed domains. Figures appear inline as PNG `display_data`. A cell that runs past its timeout is interrupted and the variables are kept; if it can't be interrupted, the kernel is restarted and the outputs say so.

```python
from opendatasci import OpenDataSciConfig
from opendatasci.sandbox.desktop import DesktopIPythonSandbox

sandbox = DesktopIPythonSandbox(
    workspace_path="/data/project", operating_system=OpenDataSciConfig().operating_system
)
try:
    await sandbox.execute_python("import pandas as pd\ndf = pd.read_csv('sales.csv')")
    result = await sandbox.execute_python("len(df)")
    print(result.execution_count, result.outputs)
finally:
    await sandbox.close()
```

### Notebooks

A `BaseNotebookManager` keeps the notebooks the agent writes in notebook mode and runs each one's code cells in its own `BaseStatefulSandbox`. `DesktopIPythonNotebookManager` keeps them as `.ipynb` files in the workspace's `opendatasci/notebooks/` folder and runs cells in a `DesktopIPythonSandbox`, interrupting one that runs past `desktop_notebook_cell_timeout`; `create_desktop_agent()` gives one to the agent (`Agent(notebook_manager=...)`), and without one there is no notebook mode.

In notebook mode the agent works with these tools:

| Tool | What it does |
|------|--------------|
| `list_notebooks` | Lists the notebooks, with each cell's id, type and first line |
| `grep_notebook` | Searches a notebook's cell sources for a regular expression |
| `read_notebook` | Reads cells in order, with their outputs: `offset` (from 0) and `limit` (default 1) |
| `read_notebook_cell` | Reads one cell by id |
| `edit_notebook_cell` | Replaces a cell's source, or adds a cell (`"python"` or `"markdown"`), creating the notebook if needed |
| `modify_notebook_cell_type` | Makes a cell a `"python"` or a `"markdown"` cell |
| `delete_notebook_cell` | Deletes a cell; asks for approval unless `request_approval=False` (default `True`), which the model is told to set only when the user asked for the deletion |
| `move_notebook_cell` | Moves a cell after another, or to the top |
| `clear_notebook_outputs` | Clears one code cell's outputs, or every cell's |
| `execute_notebook_cell` | Runs a code cell in the notebook's kernel and saves its outputs, in the foreground or the background; asks for approval, as `execute` does, only when the model sets `request_approval` (default `False`) |
| `interrupt_notebook_kernel` | Interrupts the running cell, keeping the variables |
| `restart_notebook_kernel` | Restarts the kernel, clearing the variables |

The user or other agents may change a notebook while the agent works on it, so every change is saved only if the notebook is still as it was loaded, and otherwise made again on the newer version. The agent can replace, delete or run a cell only as it last read or wrote it: the manager's `edit_cell`, `delete_cell` and `run_cell` take the source the caller last saw as `expected_source` and raise `CellChangedError` if the cell has changed since.

### Custom notebook storage

Subclass `BaseNotebookManager` to keep notebooks elsewhere. It implements the cell operations on top of four methods:

- `list_notebooks()` — the notebooks' names (plain file names, such as `churn.ipynb`), sorted.
- `_load(name)` — the notebook as an nbformat v4 `NotebookNode`, and its *version*: a token that changes whenever it is saved (an ETag, a content hash). Raise `FileNotFoundError` if there is none.
- `_save(name, notebook, *, expected_version)` — store the notebook only if its version is still `expected_version` (`None`: only if it doesn't exist yet), checking and writing atomically, and raise `NotebookChangedError` otherwise. The manager then loads the notebook again and reapplies the change, a few times before giving up.
- `async _new_kernel(name)` — a new `BaseStatefulSandbox` for the notebook's code cells.

```python
from nbformat import NotebookNode

from opendatasci.notebooks import BaseNotebookManager, NotebookChangedError
from opendatasci.sandbox import BaseStatefulSandbox


class MyNotebookManager(BaseNotebookManager):
    async def list_notebooks(self) -> list[str]: ...

    async def _load(self, name: str) -> tuple[NotebookNode, str]: ...

    async def _save(
        self, name: str, notebook: NotebookNode, *, expected_version: str | None
    ) -> None:
        # e.g. an S3 conditional write; raise NotebookChangedError on a version mismatch
        ...

    async def _new_kernel(self, name: str) -> BaseStatefulSandbox: ...
```

`DesktopIPythonNotebookManager` saves through `DesktopWorkspace`'s conditional writes (see [Workspace](workbench.md#reading-and-changing-files)), under the same lock as the agent's file tools.

## Custom sandbox

Subclass `BaseStatelessSandbox` and `BaseStatelessSandboxFactory` to implement a remote or containerised sandbox:

```python
from opendatasci.sandbox import (
    BaseStatelessSandbox,
    BaseStatelessSandboxFactory,
    SandboxExecResult,
)
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable


class MyRemoteSandbox(BaseStatelessSandbox):
    async def execute_python(
        self, code: str, on_stdout_line: Callable[[str], Awaitable[None]] | None = None
    ) -> SandboxExecResult:
        # send code to a remote executor, awaiting on_stdout_line(line) per
        # line of stdout as it's produced if streaming progress is supported …
        ...

    async def execute_command(
        self,
        command: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        expose_port: int | None = None,
    ) -> SandboxExecResult:
        # run any shell command in the workspace, with ``python3`` on the PATH …
        # A sandbox that can't expose ports returns a failed result for expose_port.
        ...

    @property
    def platform(self) -> str:
        return "Linux"  # named in the execute tool's description

    # close() is optional — override it to release external resources
    # (e.g. a remote connection); the default implementation is a no-op.
    # Optional too: controls_network, disallowed_domains() and allow_domains(),
    # for per-domain network approval, and can_expose_ports. By default the
    # sandbox's network is its deployment's, and the agent isn't offered either.


class MyRemoteSandboxFactory(BaseStatelessSandboxFactory):
    @asynccontextmanager
    async def create(self, workspace: str | None = None) -> AsyncIterator[MyRemoteSandbox]:
        # *workspace* is the agent's workspace reference (BaseWorkspace.get_reference()):
        # a local directory, or a URI such as s3://bucket/prefix/.
        sandbox = MyRemoteSandbox()
        try:
            yield sandbox
        finally:
            await sandbox.close()
```

Pass the factory to `Agent`:

```python
from opendatasci import Agent

async with Agent(
    workspace=workspace,
    sandbox_factory=MyRemoteSandboxFactory(),
    # ...and the other dependencies, as in Agent
) as agent:
    ...
```

## Reference

::: opendatasci.sandbox.base.SandboxExecResult
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.base.BaseStatelessSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.base.BaseStatelessSandboxFactory
    options:
      show_root_heading: true
      show_source: false


---

::: opendatasci.sandbox.desktop.DesktopSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.desktop.DesktopSandboxFactory
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.desktop.DesktopSandboxPolicy
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.base.StatefulExecResult
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.base.BaseStatefulSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.desktop.DesktopIPythonSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.notebooks.base.BaseNotebookManager
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.notebooks.desktop.DesktopIPythonNotebookManager
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.notebooks.base.NotebookChangedError
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.notebooks.base.CellChangedError
    options:
      show_root_heading: true
      show_source: false
