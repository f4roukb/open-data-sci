"""Notebooks the agent writes and runs, cell by cell.

The desktop implementation is in :mod:`opendatasci.notebooks.desktop`.
"""

from opendatasci.notebooks.base import (
    BaseNotebookManager,
    CellChangedError,
    NotebookChangedError,
)

__all__ = [
    "BaseNotebookManager",
    "CellChangedError",
    "NotebookChangedError",
]
