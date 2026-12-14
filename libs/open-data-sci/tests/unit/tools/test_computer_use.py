"""Unit tests for opendatasci.tools.computer_use."""

import base64
import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from pydantic import ValidationError

from opendatasci.computer_use import App, Window
from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.memory.messages import MessageOrigin, ToolOutputMessage
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.computer_use import COMPUTER_USE_TOOL_NAMES, create_computer_use_tools
from tests.unit.computer_use.test_base import VSCODE, FakeComputer

_SAY = {"summary": "s", "communication": None}


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "workspace"
    (path / "opendatasci" / "notebooks").mkdir(parents=True)
    (path / "opendatasci" / "notebooks" / "churn.ipynb").write_text("{}")
    return path


@pytest.fixture
def computer(tmp_path: Path) -> FakeComputer:
    return FakeComputer(tmp_path / "shots")


@pytest.fixture
def approval() -> AsyncMock:
    approval = AsyncMock(spec=HumanApprovalBaseManager)
    approval.ask_for_approval.return_value = True
    return approval


@pytest.fixture
def outputs() -> ToolOutputQueue:
    return ToolOutputQueue()


@pytest.fixture
def tools(
    computer: FakeComputer, workspace: Path, approval: AsyncMock, outputs: ToolOutputQueue
) -> dict[str, Any]:
    made = create_computer_use_tools(
        computer, workspace_dir=workspace, approval_manager=approval, tool_outputs=outputs
    )
    return {tool.name: tool for tool in made}


async def _call(tools: dict[str, Any], name: str, **args: Any) -> str:
    result: str = await tools[name].ainvoke({**args, **_SAY})
    return result


_NOTEBOOK = "opendatasci/notebooks/churn.ipynb"


def test_the_tools(tools: dict[str, Any]) -> None:
    assert (
        set(tools)
        == COMPUTER_USE_TOOL_NAMES
        == {
            "open_file_on_screen",
            "list_desktop_windows",
            "take_screenshot",
        }
    )


class TestOpenFileOnScreen:
    async def test_opens_a_workspace_file_in_the_app_named(
        self, tools: dict[str, Any], computer: FakeComputer, workspace: Path
    ) -> None:
        result = await _call(tools, "open_file_on_screen", path=_NOTEBOOK, app_id="code.desktop")
        assert computer.opened == [(workspace / _NOTEBOOK, VSCODE)]
        assert "Visual Studio Code" in result

    async def test_the_app_is_required(self, tools: dict[str, Any], computer: FakeComputer) -> None:
        """Not the file's default app: the user should see the app they expect."""
        with pytest.raises(ValidationError, match="app_id"):
            await _call(tools, "open_file_on_screen", path=_NOTEBOOK)
        assert computer.opened == []

    async def test_opens_the_workspace_folder(
        self, tools: dict[str, Any], computer: FakeComputer, workspace: Path
    ) -> None:
        await _call(tools, "open_file_on_screen", path=".", app_id="code.desktop")
        assert computer.opened == [(workspace, VSCODE)]

    async def test_an_unknown_app_lists_the_apps_to_choose_from(
        self, tools: dict[str, Any], computer: FakeComputer, approval: AsyncMock
    ) -> None:
        computer.apps = [VSCODE, App(id="cursor.desktop", name="Cursor")]
        result = await _call(tools, "open_file_on_screen", path=_NOTEBOOK, app_id="vscode")
        assert computer.opened == []
        approval.ask_for_approval.assert_not_awaited()
        assert "app_id" in result
        listed = json.loads(result[result.index("[") :])
        assert listed == [
            {"app_id": "code.desktop", "name": "Visual Studio Code"},
            {"app_id": "cursor.desktop", "name": "Cursor"},
        ]

    async def test_an_app_that_cannot_open_it_lists_those_that_can(
        self, tools: dict[str, Any], computer: FakeComputer
    ) -> None:
        result = await _call(
            tools, "open_file_on_screen", path=_NOTEBOOK, app_id="windsurf.desktop"
        )
        assert computer.opened == []
        assert "windsurf.desktop" in result
        assert "code.desktop" in result

    async def test_no_app_can_open_it(self, tools: dict[str, Any], computer: FakeComputer) -> None:
        computer.apps = []
        result = await _call(tools, "open_file_on_screen", path=_NOTEBOOK, app_id="code.desktop")
        assert "No app" in result
        assert "[" not in result

    @pytest.mark.parametrize("path", ["../secret.txt", "/etc/passwd"])
    async def test_only_opens_files_in_the_workspace(
        self, tools: dict[str, Any], computer: FakeComputer, path: str
    ) -> None:
        result = await _call(tools, "open_file_on_screen", path=path, app_id="code.desktop")
        assert "outside the workspace" in result
        assert computer.opened == []

    async def test_not_through_a_link_out_of_the_workspace(
        self, tools: dict[str, Any], computer: FakeComputer, workspace: Path, tmp_path: Path
    ) -> None:
        (tmp_path / "secret.txt").write_text("s")
        (workspace / "link.txt").symlink_to(tmp_path / "secret.txt")
        assert "outside the workspace" in await _call(
            tools, "open_file_on_screen", path="link.txt", app_id="code.desktop"
        )
        assert computer.opened == []

    async def test_a_missing_file(self, tools: dict[str, Any], computer: FakeComputer) -> None:
        assert "not found" in await _call(
            tools, "open_file_on_screen", path="missing.csv", app_id="code.desktop"
        )
        assert computer.opened == []

    async def test_needs_the_users_approval_by_default(
        self, tools: dict[str, Any], computer: FakeComputer, approval: AsyncMock
    ) -> None:
        approval.ask_for_approval.return_value = False
        result = await _call(tools, "open_file_on_screen", path=_NOTEBOOK, app_id="code.desktop")
        assert computer.opened == []
        assert "declined" in result
        action, description = approval.ask_for_approval.await_args.args
        assert action == f"Open {_NOTEBOOK} in Visual Studio Code"
        assert _NOTEBOOK in description
        assert approval.ask_for_approval.await_args.kwargs["heads_up"]

    async def test_without_approval_when_the_user_asked(
        self, tools: dict[str, Any], computer: FakeComputer, approval: AsyncMock
    ) -> None:
        await _call(
            tools,
            "open_file_on_screen",
            path=_NOTEBOOK,
            app_id="code.desktop",
            request_approval=False,
        )
        approval.ask_for_approval.assert_not_awaited()
        assert computer.opened

    async def test_an_app_that_fails(self, tools: dict[str, Any], computer: FakeComputer) -> None:
        async def fail(path: Path, app: App) -> None:
            from opendatasci.computer_use import ComputerUseError

            raise ComputerUseError("Could not start Visual Studio Code.")

        computer._open = fail  # type: ignore[method-assign]
        result = await _call(tools, "open_file_on_screen", path=_NOTEBOOK, app_id="code.desktop")
        assert result == "Could not start Visual Studio Code."


class TestListDesktopWindows:
    async def test_lists_the_windows(self, tools: dict[str, Any], computer: FakeComputer) -> None:
        computer.windows = [Window(id="42", app="Code", title="churn.ipynb")]
        result = await _call(tools, "list_desktop_windows")
        assert json.loads(result) == [{"window_id": "42", "app": "Code", "title": "churn.ipynb"}]

    async def test_no_windows(self, tools: dict[str, Any], computer: FakeComputer) -> None:
        computer.windows = []
        assert "No windows" in await _call(tools, "list_desktop_windows")

    async def test_a_computer_that_cannot_list_them(self, tools: dict[str, Any]) -> None:
        result = await _call(tools, "list_desktop_windows")
        assert "can't list its windows" in result
        assert "take_screenshot" in result


class TestTakeScreenshot:
    async def test_the_model_sees_the_screenshot_in_a_message_after_the_tool_step(
        self, tools: dict[str, Any], computer: FakeComputer, outputs: ToolOutputQueue
    ) -> None:
        result = await _call(tools, "take_screenshot", purpose="check the chart rendered")
        path = computer.captured[0][0]
        assert str(path) in result
        [message] = await outputs.pull()
        assert isinstance(message, ToolOutputMessage)
        assert message.origin is MessageOrigin.TOOL
        text, image = message.content
        assert "check the chart rendered" in text["text"]
        assert image["type"] == "image"
        assert image["mime_type"] == "image/png"
        assert Image.open(io.BytesIO(base64.b64decode(image["base64"]))).size == (40, 20)
        assert (await outputs.pull()) == []

    async def test_a_large_screen_is_scaled_down_for_the_model(
        self, tools: dict[str, Any], computer: FakeComputer, outputs: ToolOutputQueue
    ) -> None:
        async def capture(destination: Path, window_id: str | None) -> None:
            Image.new("RGB", (3840, 2160), "white").save(destination)

        computer._capture = capture  # type: ignore[method-assign]
        await _call(tools, "take_screenshot", purpose="p", request_approval=False)
        image = (await outputs.pull())[0].content[1]
        size = Image.open(io.BytesIO(base64.b64decode(image["base64"]))).size
        assert max(size) == 1568
        assert size[0] / size[1] == pytest.approx(16 / 9, rel=0.01)

    async def test_a_window(self, tools: dict[str, Any], computer: FakeComputer) -> None:
        computer.windows = [Window(id="42", app="Code", title="churn.ipynb")]
        await _call(tools, "take_screenshot", purpose="p", window_id="42")
        assert computer.captured[0][1] == "42"

    async def test_a_window_that_cannot_be_captured(
        self, tools: dict[str, Any], computer: FakeComputer, outputs: ToolOutputQueue
    ) -> None:
        result = await _call(tools, "take_screenshot", purpose="p", window_id="42")
        assert "can't list its windows" in result
        assert (await outputs.pull()) == []

    async def test_needs_the_users_approval_by_default(
        self,
        tools: dict[str, Any],
        computer: FakeComputer,
        approval: AsyncMock,
        outputs: ToolOutputQueue,
    ) -> None:
        approval.ask_for_approval.return_value = False
        result = await _call(tools, "take_screenshot", purpose="check the chart rendered")
        assert "declined" in result
        assert computer.captured == []
        assert (await outputs.pull()) == []
        action, description = approval.ask_for_approval.await_args.args
        assert action == "Take a screenshot of the screen"
        assert "check the chart rendered" in description
        assert "sent" in approval.ask_for_approval.await_args.kwargs["heads_up"]

    async def test_without_approval_when_the_user_asked(
        self, tools: dict[str, Any], computer: FakeComputer, approval: AsyncMock
    ) -> None:
        await _call(tools, "take_screenshot", purpose="p", request_approval=False)
        approval.ask_for_approval.assert_not_awaited()
        assert computer.captured
