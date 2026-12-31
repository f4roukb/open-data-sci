# Run code in a sandbox

The agent runs its code in a sandbox, and you don't need this page to use it: see [Sandbox limits](sandbox-limits.md) for what the code can reach. Read on to run code in the sandbox yourself, or to give the agent another one, such as a container.

## Run commands and Python

A factory creates sandboxes. Each works in one directory:

```python
from pathlib import Path

from opendatasci import OpenDataSciConfig, SandboxExecResult
from opendatasci.sandbox.desktop import DesktopSandboxFactory


async def run(workspace: Path, command: str) -> SandboxExecResult:
    factory = DesktopSandboxFactory(
        operating_system=OpenDataSciConfig().operating_system
    )
    async with factory.create(workspace=str(workspace)) as sandbox:
        return await sandbox.execute_command(command)
```

`execute_command` runs a shell command, and `execute_python` runs Python code. Each run starts fresh: files stay, variables don't.

The result has:

| Field | What it is |
|---|---|
| `success` | Whether it ran without an error |
| `stdout` | What it printed |
| `error` | What went wrong, or `None` |
| `output` | For Python, the `repr` of the variable named `result`, if the code sets one |
| `blocked_domains` | The sites it tried to reach, but may not |

Code that fails doesn't raise an exception: check `success`.

By default, code runs with your program's own interpreter. Pass a [`python_env`](python-environment.md#use-another-environment) to the factory for the agent's libraries.

## Allow sites

By default, a sandbox reaches no site. Allow some when you create it, or later:

```python
from pathlib import Path

from opendatasci import OpenDataSciConfig
from opendatasci.sandbox.desktop import DesktopSandboxFactory


async def blocked_then_allowed(workspace: Path) -> tuple[list[str], list[str]]:
    factory = DesktopSandboxFactory(
        allowed_domains=["github.com", "*.hf.co"],
        operating_system=OpenDataSciConfig().operating_system,
    )
    async with factory.create(workspace=str(workspace)) as sandbox:
        result = await sandbox.execute_command("curl -sI https://example.org")
        await sandbox.allow_domains(["example.org"])
        still_blocked = sandbox.disallowed_domains(["example.org"])
        return result.blocked_domains, still_blocked
```

`allow_domains` applies to every desktop sandbox of your program, the agents' included, until it ends.

## Keep variables between runs

`DesktopIPythonSandbox` keeps its Python process between runs, as a notebook does:

```python
from pathlib import Path

from opendatasci import OpenDataSciConfig
from opendatasci.sandbox import StatefulExecResult
from opendatasci.sandbox.desktop import DesktopIPythonSandbox


async def add(workspace: Path) -> StatefulExecResult:
    sandbox = DesktopIPythonSandbox(
        workspace, operating_system=OpenDataSciConfig().operating_system
    )
    try:
        await sandbox.execute_python("x = 1")
        return await sandbox.execute_python("x + 1")
    finally:
        await sandbox.close()
```

The outputs are those of a [notebook cell](https://nbformat.readthedocs.io/en/latest/format_description.html#code-cell-outputs), charts included. `interrupt` stops the code and keeps the variables, and `restart` starts over. It needs `ipython` in the interpreter it uses.

## Run code somewhere else

To run the agent's code in a container or on another machine, implement a sandbox and its factory:

```python
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from opendatasci.sandbox import (
    BaseStatelessSandbox,
    BaseStatelessSandboxFactory,
    SandboxExecResult,
)


class RemoteSandbox(BaseStatelessSandbox):
    def __init__(self, workspace: str | None) -> None:
        self._workspace = workspace

    async def execute_python(
        self,
        code: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxExecResult: ...

    async def execute_command(
        self,
        command: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        expose_port: int | None = None,
    ) -> SandboxExecResult: ...

    @property
    def platform(self) -> str:
        return "Linux"

    async def close(self) -> None: ...


class RemoteSandboxFactory(BaseStatelessSandboxFactory):
    @asynccontextmanager
    async def create(
        self,
        workspace: str | None = None,
        *,
        session_temp_dir: Path | None = None,
    ) -> AsyncIterator[RemoteSandbox]:
        sandbox = RemoteSandbox(workspace)
        try:
            yield sandbox
        finally:
            await sandbox.close()
```

- **`workspace` is the workspace's reference:** a directory, or a URI such as `s3://bucket/prefix/`. The sandbox must give the code those files, and save its changes back.
- **`python3` in a command must be the Python** that `execute_python` uses.
- **Call `on_stdout_line` as lines are printed,** so the agent can follow background work.
- **Network approval and servers are optional.** Override `controls_network`, `disallowed_domains` and `allow_domains`, or `can_expose_ports`, if your sandbox can do them. Otherwise, the agent isn't offered them.

Pass the factory to an [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself), as `sandbox_factory`. For AWS, there is [one ready to use](../deploy/aws.md).

## Reference

### Interfaces

::: opendatasci.sandbox.BaseStatelessSandbox
    options:
      heading_level: 4

::: opendatasci.sandbox.BaseStatelessSandboxFactory
    options:
      heading_level: 4

::: opendatasci.sandbox.BaseStatefulSandbox
    options:
      heading_level: 4

### Results

::: opendatasci.SandboxExecResult
    options:
      heading_level: 4
      members: false

::: opendatasci.sandbox.StatefulExecResult
    options:
      heading_level: 4

### On the desktop

::: opendatasci.sandbox.desktop.DesktopSandboxFactory
    options:
      heading_level: 4
      members: false

::: opendatasci.sandbox.desktop.DesktopSandbox
    options:
      heading_level: 4
      members: false

::: opendatasci.sandbox.desktop.DesktopIPythonSandbox
    options:
      heading_level: 4
      members: false

::: opendatasci.sandbox.desktop.DesktopSandboxPolicy
    options:
      heading_level: 4

::: opendatasci.sandbox.desktop.WindowsUnsandboxedPolicy
    options:
      heading_level: 4
      members: false
