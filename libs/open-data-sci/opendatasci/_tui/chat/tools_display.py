"""Tool display metadata for the TUI renderer.

Centralises ToolDisplay declarations and the global REGISTRY so the TUI
and streaming layer can look up labels and summary arguments without
knowing anything about tool internals.

Usage::

    from opendatasci._tui.tools_display import REGISTRY, ToolDisplay

    display = REGISTRY.get(ExecutePythonCodeTool.TOOL_NAME, ToolDisplay(label="Code"))
    print(display.label)  # Code
"""

import types

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.tools.coding import (
    ExecuteCliCommandTool,
    ExecutePythonCodeTool,
    ListPythonLibsTool,
    VerifyPythonCodeTool,
)
from opendatasci.tools.dataset_info import (
    ProfileDatasetTool,
    ReadDatasetInfoTool,
    UpdateDatasetInfoTool,
)
from opendatasci.tools.files import EditFileTool, ReadFileTool, WriteFileTool
from opendatasci.tools.media import RenderImageTool
from opendatasci.tools.messaging import ListAgentsTool, MessageAgentTool
from opendatasci.tools.modes import ExitPlanModeTool, ExitSelfReviewModeTool, SwitchAgentModeTool
from opendatasci.tools.python_env import InstallPythonPackagesTool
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
        display_status: When ``True`` (default) a tool-status line is shown
                        while the tool runs and kept as a breadcrumb afterwards.
                        Set to ``False`` for internal tools: only their
                        streamed ``communication`` (if any) is surfaced, never
                        the tool identity/status line.
    """

    label: str
    summary_arg: str | None = None
    display_status: bool = True


# Global registry: canonical tool name → ToolDisplay.
# _registry is the mutable backing dict; REGISTRY is the public read-only view.
_registry: dict[str, ToolDisplay] = {}
REGISTRY: types.MappingProxyType[str, ToolDisplay] = types.MappingProxyType(_registry)


def register(tool_name: str, display: ToolDisplay) -> None:
    """Associate *display* with *tool_name* in the global registry."""
    _registry[tool_name] = display


# ── Registrations ─────────────────────────────────────────────────────────────

register(ExecutePythonCodeTool.TOOL_NAME, ToolDisplay(label="Code", summary_arg="summary"))
register(ExecuteCliCommandTool.TOOL_NAME, ToolDisplay(label="Command", summary_arg="summary"))
register(
    ListPythonLibsTool.TOOL_NAME,
    ToolDisplay(label="Checking available libraries", summary_arg="summary"),
)
register(
    InstallPythonPackagesTool.TOOL_NAME,
    ToolDisplay(label="Installing packages", summary_arg="summary"),
)
register(
    SwitchAgentModeTool.TOOL_NAME,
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
register(ListAgentsTool.TOOL_NAME, ToolDisplay(label="Listing agents", summary_arg="summary"))
register(MessageAgentTool.TOOL_NAME, ToolDisplay(label="Messaging agent", summary_arg="summary"))
register(
    ListWorkspaceFilesTool.TOOL_NAME,
    ToolDisplay(label="Listing workspace files", summary_arg="summary"),
)
register(
    RenderImageTool.TOOL_NAME,
    ToolDisplay(label="Displaying image", summary_arg="summary"),
)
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
    ToolDisplay(label="Question", summary_arg="summary", display_status=False),
)
register(
    ExitSelfReviewModeTool.TOOL_NAME,
    ToolDisplay(label="Done reviewing progress", summary_arg="summary"),
)
register(
    VerifyPythonCodeTool.TOOL_NAME,
    ToolDisplay(label="Reviewing code", summary_arg="summary"),
)
