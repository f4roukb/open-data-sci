"""The computer-use manager for the computer OpenDataSci runs on."""

import os
from pathlib import Path

from opendatasci.computer_use.base import BaseComputerUseManager
from opendatasci.computer_use.linux import LinuxComputerUseManager
from opendatasci.computer_use.macos import MacOSComputerUseManager
from opendatasci.entities.operating_systems import OperatingSystem


def create_computer_use_manager(
    screenshots_dir: Path, operating_system: OperatingSystem | None
) -> BaseComputerUseManager | None:
    """This computer's manager: macOS's, or Linux's on a graphical desktop.
    ``None`` elsewhere, e.g. on a server without a display.

    Args:
        screenshots_dir: Where its screenshots are saved.
        operating_system: The computer's, e.g. the config's ``operating_system``.
    """
    if operating_system is OperatingSystem.MACOS:
        return MacOSComputerUseManager(screenshots_dir)
    if operating_system is OperatingSystem.LINUX and (
        os.environ.get("WAYLAND_DISPLAY") or os.environ.get("DISPLAY")
    ):
        return LinuxComputerUseManager(screenshots_dir)
    return None
