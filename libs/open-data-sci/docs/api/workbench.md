# Workspace

A **workspace** is the data container the agent operates on. It provides a backend-agnostic reference that the agent uses to locate datasets and derive store paths.

The only built-in implementation is `DesktopWorkspace`, which is backed by a directory on the desktop's filesystem.

## DesktopWorkspace

`DesktopWorkspace` accepts either a file path or a directory path:

- **File path** — the parent directory becomes the workspace root.
- **Directory path** — that directory is the workspace root.

```python
from opendatasci import DesktopWorkspace

# Single file — workspace root is the parent directory
ws = DesktopWorkspace("data/sales.csv")

# Directory — workspace root is the directory itself
ws = DesktopWorkspace("data/")

# Both raise FileNotFoundError if the path does not exist
```

`DesktopWorkspace` is passed to `Agent` directly when building a custom agent setup. `create_agent()` creates one automatically from the `path` argument.

```python
from opendatasci.agents.agents import Agent
from opendatasci import DesktopWorkspace, OpenDataSciConfig

workspace = DesktopWorkspace("./project/")
async with Agent(workspace=workspace, config=OpenDataSciConfig()) as agent:
    ...
```

## Reading and changing files

The agent's `read_file`, `edit_file` and `write_file` tools go through the workspace. `read_file(path)` returns the file's content with a *version* (a hash of the content). `write_file(path, content, expected_version=...)` writes only if the file is still at that version, or doesn't exist yet when `expected_version=None`, and raises `WorkspaceConflictError` otherwise. The check and the write are atomic, even across processes.

This lets the tools refuse to change a file the agent hasn't read since it last changed — e.g. because the user or another agent edited it in the meantime — instead of silently overwriting that work. Paths are relative to the workspace root; paths outside it and the internal `.opendatasci/` directory raise `PermissionError`.

## Custom workspaces

Subclass `BaseWorkspace` to implement a custom backend (S3, GCS, a database, etc.). Implement `get_reference()`, a string identifier that the rest of the stack understands, and the two file methods; `write_file` must check `expected_version` and write atomically (e.g. an S3 conditional write).

```python
from opendatasci.workspace.base import BaseWorkspace, WorkspaceFile

class S3Workspace(BaseWorkspace):
    def __init__(self, bucket: str, prefix: str) -> None:
        self._ref = f"s3://{bucket}/{prefix}"

    def get_reference(self) -> str:
        return self._ref

    async def read_file(self, path: str) -> WorkspaceFile: ...

    async def write_file(
        self, path: str, content: bytes, *, expected_version: str | None
    ) -> str: ...
```

## Reference

::: opendatasci.workspace.base.BaseWorkspace
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.workspace.base.WorkspaceFile
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.workspace.base.WorkspaceConflictError
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.workspace.desktop.DesktopWorkspace
    options:
      show_root_heading: true
      show_source: false
