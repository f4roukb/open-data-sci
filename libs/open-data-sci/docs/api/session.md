# Sandbox & Execution

The **sandbox** is an isolated Python execution environment that the agent uses to run code. All data manipulation, model training, and chart generation happen inside the sandbox — your Python environment is never modified.

The default sandbox is backed by [SRT (Sandbox Runtime)](https://github.com/dreadnode/sandbox-runtime), a lightweight subprocess-based executor. Each agent session gets its own sandbox instance. Every `execute_python()` call runs in a fresh interpreter — no Python-level state (variables, DataFrames, trained models) carries over from one call to the next, so code that depends on an earlier result must recompute or reload it. The workspace filesystem does persist across turns and is where durable outputs (files, artifacts) should be written.

## SandboxExecResult

Every code execution returns a `SandboxExecResult`:

```python
from opendatasci import SandboxExecResult

result: SandboxExecResult = await sandbox.execute_python("print(1 + 1)")

result.success    # bool — True if no exception was raised
result.stdout     # str  — captured stdout
result.output     # Any  — the return value of the last expression (if any)
result.error      # str | None — exception traceback on failure
result.code       # str  — the code that was executed
```

## Shell commands

The agent's `execute` tool runs any shell command through `sandbox.execute_command()`, Python included (`python3 -c "..."`, `python3 script.py`): `python3` is the sandbox's own interpreter. No command allowlist applies, because the sandbox itself limits what a command can reach. On the desktop, commands may read and write the workspace (except `.opendatasci/`, which is read-only), can't read credentials and other sensitive files, and reach the network only on GitHub's own hosts (`github.com`, `api.github.com`, `codeload.github.com`, `objects.githubusercontent.com`, `raw.githubusercontent.com`), so `gh` works. `gh` runs unauthenticated: the sandbox denies read access to `~/.config/gh`, so it can't pick up a host `gh auth login` session.

## Stateful sandbox

A `BaseStatefulSandbox` keeps its interpreter between calls, as a notebook's kernel does: variables, imports and loaded data stay until it is restarted. `execute_python()` returns a `StatefulExecResult` with the execution count and the outputs as [nbformat v4](https://nbformat.readthedocs.io/en/latest/format_description.html#code-cell-outputs) dicts (`stream`, `display_data`, `execute_result`, `error`), so they can be saved into a `.ipynb` file as they are.

On the desktop, `DesktopIPythonSandbox` runs an IPython shell in the same OS sandbox as `DesktopSandbox`, with the same filesystem rules and no network. Figures appear inline as PNG `display_data`. A cell that runs past its timeout is interrupted and the variables are kept; if it can't be interrupted, the kernel is restarted and the outputs say so.

```python
from opendatasci.sandbox.desktop_ipython_sandbox import DesktopIPythonSandbox

sandbox = DesktopIPythonSandbox(workspace_path="/data/project")
try:
    await sandbox.execute_python("import pandas as pd\ndf = pd.read_csv('sales.csv')")
    result = await sandbox.execute_python("len(df)")
    print(result.execution_count, result.outputs)
finally:
    await sandbox.close()
```

### Notebooks

A `BaseIPythonNotebookManager` keeps the notebooks the agent writes in notebook mode and runs each one's code cells in its own `BaseStatefulSandbox`. `DesktopIPythonNotebookManager` keeps them as `.ipynb` files in the workspace's `opendatasci/notebooks/` folder; `create_desktop_agent()` gives one to the agent (`Agent(notebook_manager=...)`), and without one there is no notebook mode.

## Custom sandbox

Subclass `BaseStatelessSandbox` and `BaseStatelessSandboxFactory` to implement a remote or containerised sandbox:

```python
from opendatasci.sandbox.base import BaseStatelessSandbox, BaseStatelessSandboxFactory, SandboxExecResult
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
        self, command: str, on_stdout_line: Callable[[str], Awaitable[None]] | None = None
    ) -> SandboxExecResult:
        # run any shell command in the workspace, with ``python3`` on the PATH …
        ...

    @property
    def platform(self) -> str:
        return "Linux"  # named in the execute tool's description
    # close() is optional — override it to release external resources
    # (e.g. a remote connection); the default implementation is a no-op.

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

::: opendatasci.sandbox.desktop_sandbox.DesktopSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.desktop_sandbox.DesktopSandboxFactory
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

::: opendatasci.sandbox.desktop_ipython_sandbox.DesktopIPythonSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.notebooks.base.BaseIPythonNotebookManager
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.notebooks.desktop.DesktopIPythonNotebookManager
    options:
      show_root_heading: true
      show_source: false
