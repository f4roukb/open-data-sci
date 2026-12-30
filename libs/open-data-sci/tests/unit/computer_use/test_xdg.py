"""Unit tests for opendatasci.computer_use._xdg. Finding and ranking apps is
tested through LinuxComputerUseManager in test_linux.py; these cover the helpers."""

from pathlib import Path

import pytest

from opendatasci.computer_use import _xdg


def _entry(exec_line: str, *, icon: str = "") -> _xdg.DesktopEntry:
    return _xdg.DesktopEntry(
        id="app.desktop",
        path=Path("/apps/app.desktop"),
        name="App",
        exec=exec_line,
        mime_types=(),
        icon=icon,
        working_dir="",
        no_display=False,
    )


@pytest.fixture(autouse=True)
def _no_mime_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "system"))


class TestExecArgv:
    def test_puts_the_file_in_place_of_its_field_code(self) -> None:
        assert _xdg.exec_argv(_entry("app --open %f"), Path("/a b")) == ["app", "--open", "/a b"]

    def test_adds_the_file_when_there_is_no_field_code(self) -> None:
        assert _xdg.exec_argv(_entry("app"), Path("/f")) == ["app", "/f"]

    def test_icon_name_and_entry_codes(self) -> None:
        argv = _xdg.exec_argv(_entry("app %i %c %k %U", icon="ic"), Path("/f"))
        assert argv == ["app", "--icon", "ic", "App", "/apps/app.desktop", "/f"]

    def test_a_malformed_command(self) -> None:
        with pytest.raises(ValueError):
            _xdg.exec_argv(_entry('app "%f'), Path("/f"))


class TestDesktopEntry:
    def test_opens_files(self) -> None:
        assert _entry("app %F").opens_files
        assert not _entry("app").opens_files


class TestFileTypes:
    def test_a_text_type_is_plain_text(self) -> None:
        assert _xdg.parent_types("text/csv") == ["text/plain"]

    def test_unknown_files(self, tmp_path: Path) -> None:
        (tmp_path / "notes").write_text("hi")
        (tmp_path / "blob").write_bytes(b"\x00\x01")
        assert _xdg.file_type(tmp_path / "notes") == "text/plain"
        assert _xdg.file_type(tmp_path / "blob") == "application/octet-stream"
        assert _xdg.file_type(tmp_path) == "inode/directory"
