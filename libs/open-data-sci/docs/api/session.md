# Sandbox & Execution

The **sandbox** is an isolated Python execution environment that the agent uses to run code. All data manipulation, model training, and chart generation happen inside the sandbox — your Python environment is never modified.

The default sandbox is backed by [SRT (Sandbox Runtime)](https://github.com/dreadnode/sandbox-runtime), a lightweight subprocess-based executor. Each agent session gets its own sandbox instance. Every `execute()` call runs in a fresh interpreter — no Python-level state (variables, DataFrames, trained models) carries over from one call to the next, so code that depends on an earlier result must recompute or reload it. The workspace filesystem does persist across turns and is where durable outputs (files, artifacts) should be written.

## SandboxExecResult

Every code execution returns a `SandboxExecResult`:

```python
from opendatasci import SandboxExecResult

result: SandboxExecResult = await sandbox.execute("print(1 + 1)")

result.success    # bool — True if no exception was raised
result.stdout     # str  — captured stdout
result.output     # Any  — the return value of the last expression (if any)
result.error      # str | None — exception traceback on failure
result.code       # str  — the code that was executed
```

## Shell commands

The agent's `execute` tool runs any shell command through `sandbox.execute_cli()`, Python included (`python3 -c "..."`, `python3 script.py`): `python3` is the sandbox's own interpreter. No command allowlist applies, because the sandbox itself limits what a command can reach. On the desktop, commands may read and write the workspace (except `.opendatasci/`, which is read-only), can't read credentials and other sensitive files, and reach the network only on GitHub's own hosts (`github.com`, `api.github.com`, `codeload.github.com`, `objects.githubusercontent.com`, `raw.githubusercontent.com`), so `gh` works. `gh` runs unauthenticated: the sandbox denies read access to `~/.config/gh`, so it can't pick up a host `gh auth login` session.

## Custom sandbox

Subclass `BaseSandbox` and `BaseSandboxFactory` to implement a remote or containerised sandbox:

```python
from opendatasci.sandbox.base import BaseSandbox, BaseSandboxFactory, SandboxExecResult
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

class MyRemoteSandbox(BaseSandbox):
    async def execute(
        self, code: str, on_stdout_line: Callable[[str], Awaitable[None]] | None = None
    ) -> SandboxExecResult:
        # send code to a remote executor, awaiting on_stdout_line(line) per
        # line of stdout as it's produced if streaming progress is supported …
        ...

    async def execute_cli(
        self, command: str, on_stdout_line: Callable[[str], Awaitable[None]] | None = None
    ) -> SandboxExecResult:
        # run any shell command in the workspace, with ``python3`` on the PATH …
        ...

    @property
    def platform(self) -> str:
        return "Linux"  # named in the execute tool's description
    # close() is optional — override it to release external resources
    # (e.g. a remote connection); the default implementation is a no-op.

class MyRemoteSandboxFactory(BaseSandboxFactory):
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

::: opendatasci.sandbox.base.BaseSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.base.BaseSandboxFactory
    options:
      show_root_heading: true
      show_source: false


---

::: opendatasci.sandbox.srt.SRTSandbox
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.sandbox.srt.SRTSandboxFactory
    options:
      show_root_heading: true
      show_source: false
