"""The computer-use manager for the computer OpenDataSci runs on."""

import os
import sys
from pathlib import Path

from opendatasci.computer_use.base import BaseComputerUseManager
from opendatasci.computer_use.linux import LinuxComputerUseManager
from opendatasci.computer_use.macos import MacOSComputerUseManager


def create_computer_use_manager(screenshots_dir: Path) -> BaseComputerUseManager | None:
    """This computer's manager: macOS's, or Linux's on a graphical desktop.
    ``None`` elsewhere, e.g. on a server without a display.

    Args:
        screenshots_dir: Where its screenshots are saved.
    """
    if sys.platform == "darwin":
        return MacOSComputerUseManager(screenshots_dir)
    if sys.platform == "linux" and (os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")):
        return LinuxComputerUseManager(screenshots_dir)
    return None
