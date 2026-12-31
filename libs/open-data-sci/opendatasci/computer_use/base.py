"""Computer use: the user's own computer, outside the agent's sandbox.

A :class:`BaseComputerUseManager` opens files in the apps installed on the
computer and takes screenshots of its screen, so the agent can show the user
its work (a notebook in VS Code, say) and see what the user sees. Each
operating system has its own implementation.
"""

import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel


class App(FrozenStrictBaseModel):
    """An app on the computer that can open a file.

    Attributes:
        id: Its desktop entry on Linux (``code.desktop``), its bundle ID on macOS
            (``com.microsoft.VSCode``).
        name: Its name, for the user.
        is_default: Whether it is the default app for the file.
    """

    id: str
    name: str
    is_default: bool = False


class Window(FrozenStrictBaseModel):
    """A window on the screen.

    Attributes:
        id: What :meth:`BaseComputerUseManager.take_screenshot` takes.
        app: The name of the app it belongs to.
        title: Its title.
    """

    id: str
    app: str
    title: str


class ComputerUseError(Exception):
    """The computer can't do what was asked, e.g. it has no screenshot service.
    The message says why, for the user or the agent."""


class AppNotFoundError(ComputerUseError):
    """The app named can't open the file. *apps* are those that can."""

    def __init__(self, message: str, apps: list[App]) -> None:
        super().__init__(message)
        self.apps = apps


def choose_app(apps: list[App], app_id: str) -> App:
    """The app of *apps* with ID *app_id*.

    Args:
        apps: The apps that can open the file.
        app_id: The one to pick.

    Raises:
        AppNotFoundError: If there is no such app.
    """
    app = next((app for app in apps if app.id == app_id), None)
    if app is None:
        raise AppNotFoundError(f"No app {app_id!r} can open the file.", apps)
    return app


class BaseComputerUseManager(ABC):
    """Opens files in the computer's apps and takes screenshots of its screen.

    Subclasses say which apps can open a file and how to start one, and how to
    list the windows and capture the screen; this class checks what is asked
    against what they list, and keeps the screenshots.

    Args:
        screenshots_dir: Where screenshots are saved. Created, readable only by
            the user, on the first screenshot.
    """

    def __init__(self, screenshots_dir: Path) -> None:
        self._screenshots_dir = screenshots_dir

    @abstractmethod
    async def list_apps(self, path: Path) -> list[App]:
        """The apps that can open the file or folder *path*, best first, its
        default app (if it has one) flagged.

        Args:
            path: The file or folder.
        """

    async def open_file(self, path: Path, app_id: str) -> App:
        """Open a file or folder in an app, and return the app.

        Args:
            path: The file or folder.
            app_id: The ID of one of its :meth:`list_apps`.

        Raises:
            FileNotFoundError: If *path* doesn't exist.
            AppNotFoundError: If *app_id* can't open *path*.
            ComputerUseError: If the app doesn't start.
        """
        path = await asyncio.to_thread(path.resolve)
        if not await asyncio.to_thread(path.exists):
            raise FileNotFoundError(f"No file {str(path)!r}.")
        app = choose_app(await self.list_apps(path), app_id)
        await self._open(path, app)
        return app

    @abstractmethod
    async def _open(self, path: Path, app: App) -> None:
        """Start *app* on the absolute *path*, without waiting for it to exit."""

    @abstractmethod
    async def list_windows(self) -> list[Window]:
        """The windows on the screen.

        Raises:
            ComputerUseError: If this computer can't list its windows (e.g. on
                Wayland, which doesn't let apps see each other's windows).
        """

    async def take_screenshot(self, window_id: str | None = None) -> Path:
        """Capture the screen as a new PNG file in the screenshots folder, and
        return its path.

        Args:
            window_id: Capture only this window, one of :meth:`list_windows`.

        Raises:
            ComputerUseError: If there is no such window, or the capture fails.
        """
        if window_id is not None and window_id not in {w.id for w in await self.list_windows()}:
            raise ComputerUseError(f"No window {window_id!r} is on the screen.")
        await asyncio.to_thread(
            self._screenshots_dir.mkdir, mode=0o700, parents=True, exist_ok=True
        )
        name = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.png"
        destination = self._screenshots_dir / name
        await self._capture(destination, window_id)
        return destination

    @abstractmethod
    async def _capture(self, destination: Path, window_id: str | None) -> None:
        """Save a PNG of the screen, or of the window *window_id*, to *destination*."""
