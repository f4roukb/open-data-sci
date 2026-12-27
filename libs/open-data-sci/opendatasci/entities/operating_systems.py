"""The operating systems OpenDataSci runs on."""

import sys
from enum import StrEnum


class OperatingSystem(StrEnum):
    """An operating system the desktop agent runs on. WSL2 is ``LINUX``."""

    LINUX = "linux"
    MACOS = "macos"
    WINDOWS = "windows"

    @classmethod
    def current(cls) -> "OperatingSystem | None":
        """This machine's, or ``None`` if OpenDataSci doesn't support it."""
        return {"linux": cls.LINUX, "darwin": cls.MACOS, "win32": cls.WINDOWS}.get(sys.platform)
