"""Notebooks in a project of a cloud service, run on its machines next to its data.

:mod:`~opendatasci.remote_notebooks.aws` (the ``aws`` extra) works with Amazon
SageMaker Unified Studio.
"""

from opendatasci.remote_notebooks.base import (
    BaseRemoteNotebookManager,
    CellRecord,
    RemoteNotebook,
    RemoteNotebookError,
    RemoteRun,
    RemoteRunStatus,
)

__all__ = [
    "BaseRemoteNotebookManager",
    "CellRecord",
    "RemoteNotebook",
    "RemoteNotebookError",
    "RemoteRun",
    "RemoteRunStatus",
]
