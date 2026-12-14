"""Computer-use tools: open workspace files in the user's apps, and see the screen.

Both act outside the agent's sandbox, so both ask the user first unless the
user asked for that action. A screenshot reaches the model as an image in a
message after the tool step (see :class:`~opendatasci.tools.base.ToolOutputQueue`),
scaled down to a size models read well.
"""

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool
from PIL import Image
from pydantic import BaseModel

from opendatasci.computer_use import (
    AppNotFoundError,
    BaseComputerUseManager,
    ComputerUseError,
    choose_app,
)
from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.memory.messages import ToolOutputMessage
from opendatasci.tools.base import OpenDataSciBaseTool, ToolOutputQueue

# The longest side of a screenshot as the model sees it: models scale larger
# images down anyway, at the cost of more tokens.
_MAX_IMAGE_EDGE = 1568

_SAY_ARGS = """\
    summary:       3-4 word status label (e.g. "Opening the notebook").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say."""


class _ComputerUseTool(OpenDataSciBaseTool):
    manager: BaseComputerUseManager

    @override
    async def _arun(self, **kwargs: Any) -> str:
        try:
            return await self._act(**kwargs)
        except ComputerUseError as exc:
            return str(exc)

    async def _act(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError


class OpenFileTool(_ComputerUseTool):
    """Open a workspace file or folder in an app on the user's computer."""

    class CallArgs(BaseModel):
        path: str
        summary: str
        communication: str | None = None
        app_id: str | None = None
        request_approval: bool = True

    TOOL_NAME: ClassVar[str] = "open_file"
    name: str = TOOL_NAME
    description: str = f"""\
Open a file or folder of the workspace in an app on the user's computer, for the
user to see or work with it: e.g. a notebook in VS Code, a chart in an image
viewer, the workspace in a code editor. The app runs outside your sandbox.

Without app_id, the file opens in its default app. When it has none, or app_id
can't open it, nothing opens and you get the apps that can, as JSON: call again
with the app_id of the one the user wants (ask them if they didn't say).

Args:
    path:             File or folder, relative to the workspace root (e.g.
                      "opendatasci/notebooks/churn.ipynb", or "." for the workspace).
    app_id:           The app to open it in. Omit for its default app.
    request_approval: True (default): the app opens only once the user approves.
                      Set False only when the user asked you to open it.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    workspace_dir: Path
    approval_manager: HumanApprovalBaseManager

    @override
    async def _act(
        self,
        path: str,
        app_id: str | None = None,
        request_approval: bool = True,
        **kwargs: Any,
    ) -> str:
        target = await asyncio.to_thread(_workspace_path, self.workspace_dir, path)
        if target is None:
            return f"'{path}' is outside the workspace."
        if not await asyncio.to_thread(target.exists):
            return f"'{path}' not found."
        apps = await self.manager.list_apps(target)
        if not apps:
            return f"No app on this computer can open '{path}'."
        try:
            app = choose_app(apps, app_id)
        except AppNotFoundError as exc:
            listed = [{"app_id": a.id, "name": a.name} for a in exc.apps]
            return (
                f"Nothing opened: {exc} Call {self.TOOL_NAME} again with the app_id of "
                f"the app to open '{path}' in:\n{json.dumps(listed, indent=1)}"
            )
        if request_approval and not await self.approval_manager.ask_for_approval(
            f"Open {path} in {app.name}",
            f"The agent wants to open {path} in {app.name}, on your computer.",
            heads_up="The app runs with your permissions, outside the agent's sandbox.",
        ):
            return f"The user declined to open '{path}' in {app.name}: ask them what they want."
        await self.manager.open_file(target, app.id)
        return f"Opened '{path}' in {app.name}."


class ListDesktopWindowsTool(_ComputerUseTool):
    """List the windows on the user's screen."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "list_desktop_windows"
    name: str = TOOL_NAME
    description: str = f"""\
List the windows on the user's screen, as JSON: their window_id (for
take_screenshot), app and title. Some computers can't list their windows
(Linux): take a screenshot of the whole screen there.

Args:
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(self, **kwargs: Any) -> str:
        try:
            windows = await self.manager.list_windows()
        except ComputerUseError as exc:
            return f"{exc} Call take_screenshot without window_id."
        if not windows:
            return "No windows are open."
        listed = [{"window_id": w.id, "app": w.app, "title": w.title} for w in windows]
        return json.dumps(listed, indent=1)


class TakeScreenshotTool(_ComputerUseTool):
    """Take a screenshot of the user's screen, or of one window."""

    class CallArgs(BaseModel):
        purpose: str
        summary: str
        communication: str | None = None
        window_id: str | None = None
        request_approval: bool = True

    TOOL_NAME: ClassVar[str] = "take_screenshot"
    name: str = TOOL_NAME
    description: str = f"""\
Take a screenshot of the user's screen, or of one window, to see what the user
sees: e.g. that a notebook you opened renders as expected, or what the user
points you to. You see the image in the next message. Everything visible is
sent to you, so take one only when you need it.

Args:
    purpose:          What you want to see, and why (e.g. "check the churn chart
                      renders in VS Code"). The user sees it when asked to approve.
    window_id:        A window from list_desktop_windows. Omit for the whole screen.
    request_approval: True (default): the screenshot is taken only once the user
                      approves. Set False only when the user asked for it.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    approval_manager: HumanApprovalBaseManager
    tool_outputs: ToolOutputQueue

    @override
    async def _act(
        self,
        purpose: str,
        window_id: str | None = None,
        request_approval: bool = True,
        **kwargs: Any,
    ) -> str:
        target = "the screen" if window_id is None else f"window {window_id}"
        if request_approval and not await self.approval_manager.ask_for_approval(
            f"Take a screenshot of {target}",
            f"The agent wants to take a screenshot of {target} to: {purpose}",
            heads_up="Everything visible in it is sent to the model's provider.",
        ):
            return "The user declined the screenshot: ask them what they want."
        path = await self.manager.take_screenshot(window_id)
        image = await asyncio.to_thread(_image_block, path)
        text = f"Screenshot of {target} ({path.name}), taken to: {purpose}"
        await self.tool_outputs.put(
            ToolOutputMessage(content=[{"type": "text", "text": text}, image])
        )
        return f"Screenshot saved to {path}. You see it in the next message."


def _workspace_path(workspace_dir: Path, path: str) -> Path | None:
    """*path* in *workspace_dir*, resolved (symlinks followed), or ``None`` if it
    leads out of the workspace."""
    root = workspace_dir.resolve()
    target = (root / path).resolve()
    return target if target.is_relative_to(root) else None


def _image_block(path: Path) -> dict[str, Any]:
    """The PNG at *path* as a content block, scaled down to fit ``_MAX_IMAGE_EDGE``."""
    with Image.open(path) as image:
        image.thumbnail((_MAX_IMAGE_EDGE, _MAX_IMAGE_EDGE))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image", "base64": data, "mime_type": "image/png"}


COMPUTER_USE_TOOL_NAMES = frozenset(
    {OpenFileTool.TOOL_NAME, ListDesktopWindowsTool.TOOL_NAME, TakeScreenshotTool.TOOL_NAME}
)


def create_computer_use_tools(
    manager: BaseComputerUseManager,
    *,
    workspace_dir: Path,
    approval_manager: HumanApprovalBaseManager,
    tool_outputs: ToolOutputQueue,
) -> list[BaseTool]:
    """The computer-use tools, for computer-use mode.

    Args:
        manager:          The user's computer.
        workspace_dir:    The workspace: only its files and folders can be opened.
        approval_manager: Asks the user before an app opens or a screenshot is taken.
        tool_outputs:     Where screenshots go, for the model to see after the tool step.
    """
    return [
        OpenFileTool(
            manager=manager, approval_manager=approval_manager, workspace_dir=workspace_dir
        ),
        ListDesktopWindowsTool(manager=manager),
        TakeScreenshotTool(
            manager=manager, approval_manager=approval_manager, tool_outputs=tool_outputs
        ),
    ]
