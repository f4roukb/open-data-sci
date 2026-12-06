"""Workspace — abstractions and desktop implementation."""

from opendatasci.workspace.base import BaseWorkspace, WorkspaceConflictError, WorkspaceFile
from opendatasci.workspace.desktop import DesktopWorkspace

__all__ = ["BaseWorkspace", "DesktopWorkspace", "WorkspaceConflictError", "WorkspaceFile"]
