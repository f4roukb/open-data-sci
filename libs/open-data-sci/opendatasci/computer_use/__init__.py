"""Computer use: open files in the user's apps, and take screenshots of their screen."""

from opendatasci.computer_use.base import (
    App,
    AppNotFoundError,
    BaseComputerUseManager,
    ComputerUseError,
    Window,
    choose_app,
)
from opendatasci.computer_use.factory import create_computer_use_manager
from opendatasci.computer_use.linux import LinuxComputerUseManager
from opendatasci.computer_use.macos import MacOSComputerUseManager

__all__ = [
    "App",
    "AppNotFoundError",
    "BaseComputerUseManager",
    "ComputerUseError",
    "LinuxComputerUseManager",
    "MacOSComputerUseManager",
    "Window",
    "choose_app",
    "create_computer_use_manager",
]
