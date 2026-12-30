"""Unit tests for opendatasci.computer_use.macos: the commands it runs, and how it
reads their answers (macOS itself isn't needed)."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from opendatasci.computer_use import App, ComputerUseError, MacOSComputerUseManager, Window


def _process(stdout: str = "", *, returncode: int = 0, stderr: str = "") -> MagicMock:
    process = MagicMock()
    process.returncode = returncode
    process.communicate = AsyncMock(return_value=(stdout.encode(), stderr.encode()))
    return process


class _Commands:
    """The commands run, each answered with the next of *outputs*."""

    def __init__(self, *outputs: MagicMock) -> None:
        self.argvs: list[list[str]] = []
        self._outputs = list(outputs)

    async def __call__(self, *argv: str, **kwargs: Any) -> MagicMock:
        self.argvs.append(list(argv))
        return self._outputs.pop(0)


def _running(commands: _Commands) -> Any:
    return patch("opendatasci.computer_use.macos.asyncio.create_subprocess_exec", new=commands)


@pytest.fixture
def notebook(tmp_path: Path) -> Path:
    path = tmp_path / "churn.ipynb"
    path.write_text("{}")
    return path


def _manager(tmp_path: Path) -> MacOSComputerUseManager:
    return MacOSComputerUseManager(tmp_path / "shots")


_APPS = [
    {"id": "com.microsoft.VSCode", "name": "Visual Studio Code", "is_default": False},
    {"id": "com.apple.TextEdit", "name": "TextEdit", "is_default": True},
    {"id": "com.microsoft.VSCode", "name": "Visual Studio Code", "is_default": False},
]


class TestListApps:
    async def test_asks_launch_services_for_the_files_apps(
        self, tmp_path: Path, notebook: Path
    ) -> None:
        commands = _Commands(_process(json.dumps(_APPS)))
        with _running(commands):
            apps = await _manager(tmp_path).list_apps(notebook)
        assert apps == [
            App(id="com.apple.TextEdit", name="TextEdit", is_default=True),
            App(id="com.microsoft.VSCode", name="Visual Studio Code"),
        ]
        argv = commands.argvs[0]
        assert argv[:4] == ["osascript", "-l", "JavaScript", "-e"]
        assert argv[5:] == [str(notebook)]

    async def test_a_failed_query(self, tmp_path: Path, notebook: Path) -> None:
        commands = _Commands(_process(returncode=1, stderr="execution error: boom"))
        with _running(commands), pytest.raises(ComputerUseError, match="boom"):
            await _manager(tmp_path).list_apps(notebook)


class TestOpen:
    async def test_opens_the_file_with_the_apps_bundle_id(
        self, tmp_path: Path, notebook: Path
    ) -> None:
        commands = _Commands(_process(json.dumps(_APPS)), _process())
        with _running(commands):
            await _manager(tmp_path).open_file(notebook, "com.microsoft.VSCode")
        assert commands.argvs[1] == ["open", "-b", "com.microsoft.VSCode", str(notebook)]

    async def test_an_app_that_does_not_open(self, tmp_path: Path, notebook: Path) -> None:
        commands = _Commands(_process(json.dumps(_APPS)), _process(returncode=1, stderr="nope"))
        with _running(commands), pytest.raises(ComputerUseError, match="nope"):
            await _manager(tmp_path).open_file(notebook, "com.microsoft.VSCode")


_WINDOWS = [{"id": "42", "app": "Code", "title": "churn.ipynb"}]


class TestWindowsAndScreenshots:
    async def test_lists_the_windows_on_screen(self, tmp_path: Path) -> None:
        commands = _Commands(_process(json.dumps(_WINDOWS)))
        with _running(commands):
            windows = await _manager(tmp_path).list_windows()
        assert windows == [Window(id="42", app="Code", title="churn.ipynb")]
        assert commands.argvs[0][:4] == ["osascript", "-l", "JavaScript", "-e"]

    async def test_captures_the_screen_silently(self, tmp_path: Path) -> None:
        commands = _Commands(_process())
        with _running(commands):
            path = await _manager(tmp_path).take_screenshot()
        assert commands.argvs == [["screencapture", "-x", str(path)]]

    async def test_captures_a_window_without_its_shadow(self, tmp_path: Path) -> None:
        commands = _Commands(_process(json.dumps(_WINDOWS)), _process())
        with _running(commands):
            path = await _manager(tmp_path).take_screenshot("42")
        assert commands.argvs[1] == ["screencapture", "-x", "-o", "-l", "42", str(path)]

    async def test_a_failed_capture(self, tmp_path: Path) -> None:
        commands = _Commands(_process(returncode=1, stderr="could not create image"))
        with _running(commands), pytest.raises(ComputerUseError, match="could not create image"):
            await _manager(tmp_path).take_screenshot()

    async def test_without_osascript(self, tmp_path: Path) -> None:
        with (
            patch(
                "opendatasci.computer_use.macos.asyncio.create_subprocess_exec",
                new=AsyncMock(side_effect=FileNotFoundError("osascript")),
            ),
            pytest.raises(ComputerUseError),
        ):
            await _manager(tmp_path).list_windows()
