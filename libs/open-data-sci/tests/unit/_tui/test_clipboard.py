"""Unit tests for the system clipboard, reached through the desktop's own tool."""

import subprocess
from typing import Any

import pytest

from opendatasci._tui import clipboard
from opendatasci.entities.operating_systems import OperatingSystem

_WAYLAND = {"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}
_X11 = {"DISPLAY": ":0"}


class Runs:
    """Stands in for subprocess.run: records each call and answers with *stdout*."""

    def __init__(self, stdout: str = "", returncode: int = 0, error: Exception | None = None):
        self.stdout, self.returncode, self.error = stdout, returncode, error
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, kwargs))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(argv, self.returncode, stdout=self.stdout)


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    """The commands on PATH; every clipboard tool to begin with."""
    commands = {"wl-copy", "wl-paste", "xclip", "pbcopy", "pbpaste"}
    monkeypatch.setattr(clipboard.shutil, "which", lambda name: name if name in commands else None)
    return commands


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> Runs:
    fake = Runs()
    monkeypatch.setattr(clipboard.subprocess, "run", fake)
    return fake


class TestMissingPackage:
    def test_wayland_needs_wl_clipboard(self, installed: set[str]) -> None:
        installed -= {"wl-copy", "wl-paste"}
        assert (
            clipboard.missing_package(environ=_WAYLAND, operating_system=OperatingSystem.LINUX)
            == "wl-clipboard"
        )

    def test_x11_needs_xclip(self, installed: set[str]) -> None:
        installed.discard("xclip")
        assert (
            clipboard.missing_package(environ=_X11, operating_system=OperatingSystem.LINUX)
            == "xclip"
        )

    def test_nothing_is_missing_once_the_tool_is_installed(self, installed: set[str]) -> None:
        assert (
            clipboard.missing_package(environ=_WAYLAND, operating_system=OperatingSystem.LINUX)
            is None
        )

    def test_macos_always_has_its_tool(self, installed: set[str]) -> None:
        installed.clear()
        assert clipboard.missing_package(environ={}, operating_system=OperatingSystem.MACOS) is None

    @pytest.mark.parametrize(
        "environ",
        [
            {},  # no desktop: a console or a container
            {**_WAYLAND, "SSH_CONNECTION": "10.0.0.2 51000 10.0.0.1 22"},  # the remote's desktop
        ],
    )
    def test_nothing_to_install_without_a_desktop_here(
        self, installed: set[str], environ: dict[str, str]
    ) -> None:
        installed.clear()
        assert (
            clipboard.missing_package(environ=environ, operating_system=OperatingSystem.LINUX)
            is None
        )


class TestCopy:
    def test_wayland_copies_with_wl_copy(self, installed: set[str], runs: Runs) -> None:
        assert clipboard.copy("héllo", environ=_WAYLAND, operating_system=OperatingSystem.LINUX)
        argv, kwargs = runs.calls[0]
        assert argv == ["wl-copy"]
        assert kwargs["input"] == "héllo"

    def test_x11_copies_with_xclip(self, installed: set[str], runs: Runs) -> None:
        assert clipboard.copy("x", environ=_X11, operating_system=OperatingSystem.LINUX)
        assert runs.calls[0][0] == ["xclip", "-selection", "clipboard"]

    def test_macos_copies_with_pbcopy(self, installed: set[str], runs: Runs) -> None:
        assert clipboard.copy("x", environ={}, operating_system=OperatingSystem.MACOS)
        assert runs.calls[0][0] == ["pbcopy"]

    def test_the_tools_output_is_not_waited_on(self, installed: set[str], runs: Runs) -> None:
        # wl-copy and xclip stay in the background to serve the clipboard: reading
        # their output would wait for them to exit.
        clipboard.copy("x", environ=_WAYLAND, operating_system=OperatingSystem.LINUX)
        _argv, kwargs = runs.calls[0]
        assert kwargs["stdout"] is subprocess.DEVNULL
        assert kwargs["stderr"] is subprocess.DEVNULL

    def test_no_copy_without_the_tool(self, installed: set[str], runs: Runs) -> None:
        installed.clear()
        assert not clipboard.copy("x", environ=_WAYLAND, operating_system=OperatingSystem.LINUX)
        assert runs.calls == []

    @pytest.mark.parametrize(
        "fake",
        [
            Runs(returncode=1),
            Runs(error=subprocess.TimeoutExpired("wl-copy", 2)),
            Runs(error=OSError()),
        ],
    )
    def test_a_failing_tool_is_no_copy(
        self, installed: set[str], monkeypatch: pytest.MonkeyPatch, fake: Runs
    ) -> None:
        monkeypatch.setattr(clipboard.subprocess, "run", fake)
        assert not clipboard.copy("x", environ=_WAYLAND, operating_system=OperatingSystem.LINUX)


class TestPaste:
    def test_wayland_pastes_with_wl_paste(
        self, installed: set[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = Runs(stdout="sk-123")
        monkeypatch.setattr(clipboard.subprocess, "run", fake)
        assert clipboard.paste(environ=_WAYLAND, operating_system=OperatingSystem.LINUX) == "sk-123"
        assert fake.calls[0][0] == ["wl-paste", "--no-newline"]

    def test_x11_pastes_with_xclip(
        self, installed: set[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = Runs(stdout="a\nb")
        monkeypatch.setattr(clipboard.subprocess, "run", fake)
        assert clipboard.paste(environ=_X11, operating_system=OperatingSystem.LINUX) == "a\nb"
        assert fake.calls[0][0] == ["xclip", "-selection", "clipboard", "-o"]

    def test_no_paste_without_the_tool(self, installed: set[str], runs: Runs) -> None:
        installed.clear()
        assert clipboard.paste(environ=_WAYLAND, operating_system=OperatingSystem.LINUX) is None

    def test_an_empty_clipboard_is_no_paste(self, installed: set[str], runs: Runs) -> None:
        # wl-paste fails when the clipboard holds nothing (or nothing textual).
        runs.returncode = 1
        assert clipboard.paste(environ=_WAYLAND, operating_system=OperatingSystem.LINUX) is None
