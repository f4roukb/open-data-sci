"""The operating systems OpenDataSci runs on."""

from enum import StrEnum


class OperatingSystem(StrEnum):
    """An operating system the desktop agent runs on. WSL2 is ``LINUX``."""

    LINUX = "linux"
    MACOS = "macos"
    WINDOWS = "windows"
