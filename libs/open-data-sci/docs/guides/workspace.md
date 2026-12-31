# Workspace

The **workspace** is the folder the agent works in: your data, and what the agent makes from it. On the desktop, it is a directory on your machine. On AWS, it is a [folder in S3](../api/cloud.md).

`create_desktop_agent` takes its path:

- **A directory** is the workspace.
- **A file** makes the directory that holds it the workspace. The agent can use the other files there too.

!!! warning "The agent works on your files where they are"
    It can change or delete them. Keep a copy, or use version control, for anything you can't afford to lose.

## What the agent adds

```
my-project/
├── sales.csv                 # your data
├── opendatasci/
│   ├── artifacts/            # results worth keeping, such as trained models
│   └── notebooks/            # the notebooks it writes
└── .opendatasci/
    ├── knowledge/            # its notes on your datasets
    └── skills/               # this workspace's own skills
```

`opendatasci/` is for you to browse. `.opendatasci/` is the agent's: its [memory](../api/memory.md) and your [skills](../api/skills.md).

## Files changed by someone else

You and several agents can work in the same workspace. The agent's file tools never overwrite a change they haven't seen: if a file changed since the agent read it, the agent has to read it again first.

Your code can do the same. Every file has a version, and a write says which version it replaces:

```python
from pathlib import Path

from opendatasci import DesktopWorkspace
from opendatasci.workspace import WorkspaceConflictError


async def add_line(directory: Path, path: str, line: str) -> bool:
    """Add *line* to a file, unless someone changes it at the same time."""
    workspace = DesktopWorkspace(directory)
    file = await workspace.read_file(path)
    content = file.content + line.encode() + b"\n"
    try:
        await workspace.write_file(path, content, expected_version=file.version)
    except WorkspaceConflictError:
        return False
    return True
```

To create a file, pass `expected_version=None`: the write fails if the file exists.

Paths are relative to the workspace. A path outside it, or in `.opendatasci/` other than its skills, raises `PermissionError`.

This protects files from the file tools only. Commands and notebook cells write to files directly.

## Keep files somewhere else

To keep workspaces in another storage service, implement `BaseWorkspace` and pass it to an [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself). It needs a reference, which the sandbox uses to find the files, and three methods:

```python
from opendatasci.workspace import BaseWorkspace, WorkspaceFile


class GCSWorkspace(BaseWorkspace):
    def __init__(self, bucket: str, prefix: str) -> None:
        self._reference = f"gs://{bucket}/{prefix}"

    def get_reference(self) -> str:
        return self._reference

    async def read_file(self, path: str) -> WorkspaceFile: ...

    async def get_version(self, path: str) -> str: ...

    async def write_file(
        self, path: str, content: bytes, *, expected_version: str | None
    ) -> str: ...
```

- **`write_file` must check the version and write in one step**, for example with a conditional request. Otherwise, two agents can overwrite each other.
- **Set `local_directory` only for a directory on this machine.** With it, the agent gets the [tools marked "Desktop"](tools.md#built-in-tools).
- **The sandbox must understand the reference.** See [Run code somewhere else](sandbox.md#run-code-somewhere-else).

## Reference

::: opendatasci.DesktopWorkspace
    options:
      members: false

::: opendatasci.workspace.BaseWorkspace

::: opendatasci.workspace.WorkspaceFile

::: opendatasci.workspace.WorkspaceConflictError
