"""Unit tests for opendatasci.computer_use.base."""

import stat
from pathlib import Path

import pytest
from PIL import Image

from opendatasci.computer_use import (
    App,
    AppNotFoundError,
    BaseComputerUseManager,
    ComputerUseError,
    Window,
    choose_app,
)

VSCODE = App(id="code.desktop", name="Visual Studio Code")
EDITOR = App(id="editor.desktop", name="Text Editor", is_default=True)


class FakeComputer(BaseComputerUseManager):
    """A computer with the given apps and windows, which records what it opens and
    captures blank screenshots."""

    def __init__(
        self,
        screenshots_dir: Path,
        apps: list[App] | None = None,
        windows: list[Window] | None = None,
    ) -> None:
        super().__init__(screenshots_dir)
        self.apps = [EDITOR, VSCODE] if apps is None else apps
        # None: this computer can't list its windows.
        self.windows = windows
        self.opened: list[tuple[Path, App]] = []
        self.captured: list[tuple[Path, str | None]] = []

    async def list_apps(self, path: Path) -> list[App]:
        return self.apps

    async def _open(self, path: Path, app: App) -> None:
        self.opened.append((path, app))

    async def list_windows(self) -> list[Window]:
        if self.windows is None:
            raise ComputerUseError("This computer can't list its windows.")
        return self.windows

    async def _capture(self, destination: Path, window_id: str | None) -> None:
        Image.new("RGB", (40, 20), "white").save(destination)
        self.captured.append((destination, window_id))


class TestChooseApp:
    def test_the_default_app_when_none_is_named(self) -> None:
        assert choose_app([VSCODE, EDITOR], None) == EDITOR

    def test_the_named_app(self) -> None:
        assert choose_app([VSCODE, EDITOR], "code.desktop") == VSCODE

    def test_no_default_app(self) -> None:
        with pytest.raises(AppNotFoundError) as caught:
            choose_app([VSCODE], None)
        assert caught.value.apps == [VSCODE]

    def test_an_app_that_cannot_open_the_file(self) -> None:
        with pytest.raises(AppNotFoundError) as caught:
            choose_app([VSCODE, EDITOR], "cursor.desktop")
        assert caught.value.apps == [VSCODE, EDITOR]
        assert "cursor.desktop" in str(caught.value)


class TestOpenFile:
    async def test_opens_the_file_in_its_default_app(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots")
        (tmp_path / "a.ipynb").write_text("{}")
        assert await computer.open_file(tmp_path / "a.ipynb") == EDITOR
        assert computer.opened == [(tmp_path / "a.ipynb", EDITOR)]

    async def test_opens_the_file_in_the_app_named(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots")
        (tmp_path / "a.ipynb").write_text("{}")
        assert await computer.open_file(tmp_path / "a.ipynb", "code.desktop") == VSCODE
        assert computer.opened == [(tmp_path / "a.ipynb", VSCODE)]

    async def test_the_app_is_given_an_absolute_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        computer = FakeComputer(tmp_path / "shots")
        (tmp_path / "a.ipynb").write_text("{}")
        monkeypatch.chdir(tmp_path)
        await computer.open_file(Path("a.ipynb"))
        assert computer.opened[0][0] == tmp_path / "a.ipynb"

    async def test_nothing_is_opened_without_an_app(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots", apps=[VSCODE])
        (tmp_path / "a.ipynb").write_text("{}")
        with pytest.raises(AppNotFoundError):
            await computer.open_file(tmp_path / "a.ipynb")
        assert computer.opened == []

    async def test_a_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            await FakeComputer(tmp_path / "shots").open_file(tmp_path / "missing.ipynb")


class TestTakeScreenshot:
    async def test_saves_a_png_in_the_screenshots_folder(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots")
        path = await computer.take_screenshot()
        assert path.parent == tmp_path / "shots"
        assert path.suffix == ".png"
        assert computer.captured == [(path, None)]

    async def test_each_screenshot_has_its_own_file(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots")
        assert await computer.take_screenshot() != await computer.take_screenshot()

    async def test_only_the_user_can_read_the_screenshots(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots")
        await computer.take_screenshot()
        assert stat.S_IMODE((tmp_path / "shots").stat().st_mode) == 0o700

    async def test_captures_a_window_on_screen(self, tmp_path: Path) -> None:
        window = Window(id="42", app="Code", title="a.ipynb")
        computer = FakeComputer(tmp_path / "shots", windows=[window])
        await computer.take_screenshot("42")
        assert computer.captured[0][1] == "42"

    async def test_a_window_not_on_screen(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots", windows=[])
        with pytest.raises(ComputerUseError, match="7"):
            await computer.take_screenshot("7")
        assert computer.captured == []

    async def test_a_window_where_windows_cannot_be_listed(self, tmp_path: Path) -> None:
        computer = FakeComputer(tmp_path / "shots")
        with pytest.raises(ComputerUseError):
            await computer.take_screenshot("42")
        assert computer.captured == []
