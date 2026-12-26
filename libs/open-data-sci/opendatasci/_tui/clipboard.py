"""The system clipboard, through the desktop's own tool.

Textual copies by asking the terminal (OSC 52), which some terminals ignore
(those built on VTE, such as GNOME's), and it pastes only what was copied in
the app. The desktop's tool reaches the real clipboard in any terminal:
``wl-copy``/``wl-paste`` on Wayland, ``xclip`` on X11, ``pbcopy``/``pbpaste``
on macOS. Over SSH, the desktop is the remote one, so there is none to use.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass

_TIMEOUT_SECONDS = 2


@dataclass(frozen=True)
class _Tool:
    package: str  # the system package that provides it
    copy: tuple[str, ...]
    paste: tuple[str, ...]


_WAYLAND = _Tool("wl-clipboard", ("wl-copy",), ("wl-paste", "--no-newline"))
_X11 = _Tool(
    "xclip", ("xclip", "-selection", "clipboard"), ("xclip", "-selection", "clipboard", "-o")
)
_MACOS = _Tool("", ("pbcopy",), ("pbpaste",))  # part of macOS: nothing to install


def _tool(environ: Mapping[str, str] | None, platform: str | None) -> _Tool | None:
    """The tool for this desktop, or ``None`` when there's no desktop here."""
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        return _MACOS
    if not platform.startswith("linux") or "SSH_CONNECTION" in environ:
        return None
    if environ.get("WAYLAND_DISPLAY"):
        return _WAYLAND
    if environ.get("DISPLAY"):
        return _X11
    return None


def _installed(tool: _Tool | None) -> _Tool | None:
    if tool is None or shutil.which(tool.copy[0]) is None:
        return None
    return tool


def missing_package(
    *, environ: Mapping[str, str] | None = None, platform: str | None = None
) -> str | None:
    """The system package to install for copy and paste, or ``None`` if none is needed."""
    tool = _tool(environ, platform)
    if tool is None or not tool.package or _installed(tool) is not None:
        return None
    return tool.package


def copy(
    text: str, *, environ: Mapping[str, str] | None = None, platform: str | None = None
) -> bool:
    """Put *text* on the system clipboard; ``False`` when that wasn't possible."""
    tool = _installed(_tool(environ, platform))
    if tool is None:
        return False
    try:
        # The tool stays in the background serving the clipboard: never wait on its output.
        result = subprocess.run(
            list(tool.copy),
            input=text,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def paste(*, environ: Mapping[str, str] | None = None, platform: str | None = None) -> str | None:
    """The text on the system clipboard, or ``None`` when it can't be read or holds none."""
    tool = _installed(_tool(environ, platform))
    if tool is None:
        return None
    try:
        result = subprocess.run(
            list(tool.paste),
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None
