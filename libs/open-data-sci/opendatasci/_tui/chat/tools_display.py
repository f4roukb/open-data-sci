"""Tool display metadata for the TUI renderer.

Centralises ToolDisplay declarations and the global REGISTRY so the TUI
and streaming layer can look up labels and summary arguments without
knowing anything about tool internals.

Usage::

    from opendatasci._tui.chat.tools_display import REGISTRY, ToolDisplay
    from opendatasci.tools.coding import ExecuteTool

    display = REGISTRY.get(ExecuteTool.TOOL_NAME, ToolDisplay(label="Command"))
    print(display.label)  # Command
"""

import types

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.tools.coding import (
    ExecuteTool,
    ListPythonPackagesTool,
)
from opendatasci.tools.computer_use import (
    ListDesktopWindowsTool,
    OpenFileOnScreenTool,
    TakeScreenshotTool,
)
from opendatasci.tools.databases import QueryDatabaseTool
from opendatasci.tools.dataset_info import (
    ProfileDatasetTool,
    ReadDatasetInfoTool,
    UpdateDatasetInfoTool,
)
from opendatasci.tools.files import (
    EditFileTool,
    GrepTool,
    ReadFileTool,
    ViewImageTool,
    WriteFileTool,
)
from opendatasci.tools.messaging import ListAgentsTool, MessageAgentTool
from opendatasci.tools.modes import (
    ExitComputerUseModeTool,
    ExitNotebookModeTool,
    ExitPlanModeTool,
    ExitSelfReviewModeTool,
    SwitchModeTool,
)
from opendatasci.tools.notebooks import (
    ClearNotebookOutputsTool,
    DeleteNotebookCellTool,
    EditNotebookCellTool,
    ExecuteNotebookCellTool,
    GrepNotebookTool,
    InterruptNotebookKernelTool,
    ListNotebooksTool,
    ModifyNotebookCellTypeTool,
    MoveNotebookCellTool,
    ReadNotebookCellTool,
    ReadNotebookTool,
    RestartNotebookKernelTool,
)
from opendatasci.tools.python_env import InstallFromPyPITool
from opendatasci.tools.remote_notebooks import (
    CheckRemoteNotebookRunTool,
    DownloadRemoteNotebookTool,
    ListRemoteNotebooksTool,
    RunRemoteNotebookTool,
    StopRemoteNotebookRunTool,
    UploadRemoteNotebookTool,
)
from opendatasci.tools.skills import ListSkillsTool, LoadSkillTool
from opendatasci.tools.tasks import (
    CheckTaskTool,
    ListTasksTool,
    MonitorTaskTool,
    StopTaskTool,
    TaskTool,
)
from opendatasci.tools.user_interaction import AskUserMcqTool
from opendatasci.tools.web import FetchUrlTool, WebSearchTool
from opendatasci.tools.workspace import ListWorkspaceFilesTool


class ToolDisplay(FrozenStrictBaseModel):
    """Display metadata for a single tool.

    Attributes:
        label:          Human-readable tool name shown in the TUI
                        (e.g. ``"Python"``, ``"Web Search"``).
        summary_arg:    Name of the tool argument whose value is used as the
                        short summary line in the ephemeral block.  ``None``
                        means no summary (the block shows only the label and
                        communication).
        show_tool_call: When ``True`` (default) a tool-status line is shown
                        while the tool runs and kept as a breadcrumb afterwards,
                        if the user shows tool calls (/config > Display > Tool
                        calls). ``False`` never shows it: only the tool's
                        streamed ``communication`` (if any) is surfaced.
    """

    label: str
    summary_arg: str | None = None
    show_tool_call: bool = True


# Global registry: canonical tool name → ToolDisplay.
# _registry is the mutable backing dict; REGISTRY is the public read-only view.
_registry: dict[str, ToolDisplay] = {}
REGISTRY: types.MappingProxyType[str, ToolDisplay] = types.MappingProxyType(_registry)


def register(tool_name: str, display: ToolDisplay) -> None:
    """Associate *display* with *tool_name* in the global registry."""
    _registry[tool_name] = display


# ── Registrations ─────────────────────────────────────────────────────────────

register(ExecuteTool.TOOL_NAME, ToolDisplay(label="Command", summary_arg="summary"))
register(
    ListPythonPackagesTool.TOOL_NAME,
    ToolDisplay(label="Checking available libraries", summary_arg="summary"),
)
register(
    InstallFromPyPITool.TOOL_NAME,
    ToolDisplay(label="Installing packages", summary_arg="summary"),
)
register(
    ListRemoteNotebooksTool.TOOL_NAME,
    ToolDisplay(label="Listing SageMaker notebooks", summary_arg="summary"),
)
register(
    DownloadRemoteNotebookTool.TOOL_NAME,
    ToolDisplay(label="Downloading from SageMaker", summary_arg="summary"),
)
register(
    UploadRemoteNotebookTool.TOOL_NAME,
    ToolDisplay(label="Uploading to SageMaker", summary_arg="summary"),
)
register(
    RunRemoteNotebookTool.TOOL_NAME,
    ToolDisplay(label="Running in SageMaker", summary_arg="summary"),
)
register(
    CheckRemoteNotebookRunTool.TOOL_NAME,
    ToolDisplay(label="Checking SageMaker run", summary_arg="summary"),
)
register(
    StopRemoteNotebookRunTool.TOOL_NAME,
    ToolDisplay(label="Stopping SageMaker run", summary_arg="summary"),
)
register(QueryDatabaseTool.TOOL_NAME, ToolDisplay(label="Querying database", summary_arg="summary"))
register(
    SwitchModeTool.TOOL_NAME,
    ToolDisplay(label="Switching mode", summary_arg="summary"),
)
register(ExitPlanModeTool.TOOL_NAME, ToolDisplay(label="Planning complete", summary_arg="summary"))
register(LoadSkillTool.TOOL_NAME, ToolDisplay(label="Loading skill", summary_arg="summary"))
register(
    ListSkillsTool.TOOL_NAME,
    ToolDisplay(label="Checking available skills", summary_arg="summary"),
)
register(TaskTool.TOOL_NAME, ToolDisplay(label="Spawning workers", summary_arg="summary"))
register(
    CheckTaskTool.TOOL_NAME,
    ToolDisplay(label="Checking task status", summary_arg="summary"),
)
register(
    ListTasksTool.TOOL_NAME,
    ToolDisplay(label="Listing background tasks", summary_arg="summary"),
)
register(StopTaskTool.TOOL_NAME, ToolDisplay(label="Stopping task", summary_arg="summary"))
register(
    MonitorTaskTool.TOOL_NAME,
    ToolDisplay(label="Monitoring task", summary_arg="summary"),
)
register(
    ReadDatasetInfoTool.TOOL_NAME,
    ToolDisplay(
        label="Reading dataset information",
        summary_arg="summary",
    ),
)
register(
    UpdateDatasetInfoTool.TOOL_NAME,
    ToolDisplay(label="Updating dataset notes", summary_arg="summary"),
)
register(
    ProfileDatasetTool.TOOL_NAME,
    ToolDisplay(label="Profiling dataset", summary_arg="summary"),
)
register(ReadFileTool.TOOL_NAME, ToolDisplay(label="Reading file", summary_arg="summary"))
register(EditFileTool.TOOL_NAME, ToolDisplay(label="Editing file", summary_arg="summary"))
register(WriteFileTool.TOOL_NAME, ToolDisplay(label="Writing file", summary_arg="summary"))
register(ViewImageTool.TOOL_NAME, ToolDisplay(label="Viewing image", summary_arg="summary"))
register(ListAgentsTool.TOOL_NAME, ToolDisplay(label="Listing agents", summary_arg="summary"))
register(MessageAgentTool.TOOL_NAME, ToolDisplay(label="Messaging agent", summary_arg="summary"))
register(
    ListWorkspaceFilesTool.TOOL_NAME,
    ToolDisplay(label="Listing workspace files", summary_arg="summary"),
)
register(GrepTool.TOOL_NAME, ToolDisplay(label="Searching files", summary_arg="summary"))
register(
    WebSearchTool.TOOL_NAME,
    ToolDisplay(label="Searching the web", summary_arg="summary"),
)
register(
    FetchUrlTool.TOOL_NAME,
    ToolDisplay(label="Fetching web content", summary_arg="summary"),
)
register(
    AskUserMcqTool.TOOL_NAME,
    ToolDisplay(label="Question", summary_arg="summary", show_tool_call=False),
)
register(
    ExitSelfReviewModeTool.TOOL_NAME,
    ToolDisplay(label="Done reviewing progress", summary_arg="summary"),
)
register(
    ExitNotebookModeTool.TOOL_NAME,
    ToolDisplay(label="Leaving notebook mode", summary_arg="summary"),
)
register(
    ExitComputerUseModeTool.TOOL_NAME,
    ToolDisplay(label="Leaving computer use mode", summary_arg="summary"),
)
register(
    OpenFileOnScreenTool.TOOL_NAME, ToolDisplay(label="Opening in an app", summary_arg="summary")
)
register(
    ListDesktopWindowsTool.TOOL_NAME, ToolDisplay(label="Listing windows", summary_arg="summary")
)
register(
    TakeScreenshotTool.TOOL_NAME, ToolDisplay(label="Taking a screenshot", summary_arg="summary")
)
register(ListNotebooksTool.TOOL_NAME, ToolDisplay(label="Listing notebooks", summary_arg="summary"))
register(GrepNotebookTool.TOOL_NAME, ToolDisplay(label="Searching notebook", summary_arg="summary"))
register(ReadNotebookTool.TOOL_NAME, ToolDisplay(label="Reading notebook", summary_arg="summary"))
register(ReadNotebookCellTool.TOOL_NAME, ToolDisplay(label="Reading cell", summary_arg="summary"))
register(
    ModifyNotebookCellTypeTool.TOOL_NAME,
    ToolDisplay(label="Changing cell type", summary_arg="summary"),
)
register(EditNotebookCellTool.TOOL_NAME, ToolDisplay(label="Editing cell", summary_arg="summary"))
register(
    DeleteNotebookCellTool.TOOL_NAME, ToolDisplay(label="Deleting cell", summary_arg="summary")
)
register(MoveNotebookCellTool.TOOL_NAME, ToolDisplay(label="Moving cell", summary_arg="summary"))
register(
    ClearNotebookOutputsTool.TOOL_NAME, ToolDisplay(label="Clearing outputs", summary_arg="summary")
)
register(
    ExecuteNotebookCellTool.TOOL_NAME, ToolDisplay(label="Running cell", summary_arg="summary")
)
register(
    RestartNotebookKernelTool.TOOL_NAME,
    ToolDisplay(label="Restarting kernel", summary_arg="summary"),
)
register(
    InterruptNotebookKernelTool.TOOL_NAME,
    ToolDisplay(label="Interrupting kernel", summary_arg="summary"),
)
