# Workspace

A **workspace** is the data container the agent operates on. It provides a backend-agnostic reference that the agent uses to locate datasets and derive store paths.

`DesktopWorkspace` is backed by a directory on the desktop's filesystem; `S3Workspace` by an S3 prefix ([Deploying on AWS](cloud.md)).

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

`create_desktop_agent()` creates one from its `path` argument; when [constructing `Agent` directly](../guides/create-an-agent.md#choose-every-part-yourself), pass one as `workspace`.

## What the agent adds to it

A desktop workspace is the directory holding your data. The agent keeps its own files in two folders beside it:

```
my-project/
├── data.csv
├── data2.parquet
├── opendatasci/
│   ├── artifacts/            # outputs the agent's code writes
│   └── notebooks/            # notebooks the agent writes in notebook mode (desktop)
└── .opendatasci/            # managed by OpenDataSci
    ├── knowledge/            # dataset profiles and notes, as an OKF bundle (auto-managed)
    └── skills/               # optional — custom skill folders 
```

## Reading and changing files

The agent's `read_file`, `edit_file` and `write_file` tools go through the workspace. `read_file(path)` returns the file's content with a *version* (a hash of the content). `write_file(path, content, expected_version=...)` writes only if the file is still at that version, or doesn't exist yet when `expected_version=None`, and raises `WorkspaceConflictError` otherwise. The check and the write are atomic, even across processes.

This lets the tools refuse to change a file the agent hasn't read since it last changed — e.g. because the user or another agent edited it in the meantime — instead of silently overwriting that work. Paths are relative to the workspace root; paths outside it and the internal `.opendatasci/` directory raise `PermissionError` (`DesktopWorkspace` lets the agent write its own skills in `.opendatasci/skills/`).

## Custom workspaces

Subclass `BaseWorkspace` to implement a custom backend (GCS, a database, etc.). Implement `get_reference()`, a string identifier that the rest of the stack understands, and the three file methods (`read_file`, `get_version`, `write_file`); `write_file` must check `expected_version` and write atomically (e.g. an S3 conditional write). Override `local_directory` only if the workspace is a directory on this machine: the agent then also gets the tools that work on local files (listing the workspace, profiling datasets, querying databases).

```python
from opendatasci.workspace import BaseWorkspace, WorkspaceFile


class GCSWorkspace(BaseWorkspace):
    def __init__(self, bucket: str, prefix: str) -> None:
        self._ref = f"gs://{bucket}/{prefix}"

    def get_reference(self) -> str:
        return self._ref

    async def read_file(self, path: str) -> WorkspaceFile: ...

    async def get_version(self, path: str) -> str: ...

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
