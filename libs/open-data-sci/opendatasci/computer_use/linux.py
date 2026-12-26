"""Computer use on a Linux desktop: apps from the freedesktop.org standards,
screenshots from xdg-desktop-portal."""

import asyncio
import shutil
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse

from opendatasci.computer_use import _xdg
from opendatasci.computer_use.base import App, BaseComputerUseManager, ComputerUseError, Window


class LinuxComputerUseManager(BaseComputerUseManager):
    """Opens files in the desktop's apps, and captures the whole screen.

    The apps that can open a file are, in this order: its default app, the apps
    registered for its type or a parent type (a notebook is JSON, which is text),
    then any other app that opens files. The last are needed because many
    editors, VS Code among them, register no file types.

    Windows can't be listed or captured on their own: Wayland doesn't let apps
    see each other's windows.
    """

    async def list_apps(self, path: Path) -> list[App]:
        return await asyncio.to_thread(_list_apps, path)

    async def _open(self, path: Path, app: App) -> None:
        entry = (await asyncio.to_thread(_xdg.desktop_entries)).get(app.id)
        if entry is None:
            raise ComputerUseError(f"{app.name} is no longer installed.")
        try:
            argv = _xdg.exec_argv(entry, path)
        except ValueError as exc:
            raise ComputerUseError(f"{app.name} has a malformed command: {exc}") from exc
        working_dir = Path(entry.working_dir) if entry.working_dir else None
        if working_dir is not None and not await asyncio.to_thread(working_dir.is_dir):
            working_dir = None
        try:
            await asyncio.create_subprocess_exec(
                *argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                cwd=working_dir,
            )
        except OSError as exc:
            raise ComputerUseError(f"{app.name} didn't start: {exc}") from exc

    async def list_windows(self) -> list[Window]:
        raise ComputerUseError(
            "This computer can't list its windows (Linux): screenshots capture the whole screen."
        )

    async def _capture(self, destination: Path, window_id: str | None) -> None:
        # Imported here: D-Bus comes with the desktop extra.
        from opendatasci.computer_use._portal import portal_screenshot

        uri = urlparse(await portal_screenshot())
        if uri.scheme != "file":
            raise ComputerUseError(f"The screenshot isn't a file: {uri.geturl()}")
        # The portal saves it among the user's pictures: move it with the others.
        await asyncio.to_thread(shutil.move, unquote(uri.path), destination)


def _list_apps(path: Path) -> list[App]:
    mime = _xdg.file_type(path)
    types = [mime, *_xdg.parent_types(mime)]
    entries = _xdg.desktop_entries()
    default = _xdg.default_app_id(types, entries)

    def rank(entry: _xdg.DesktopEntry) -> int | None:
        """Where *entry* comes: first if it's the default, else by the nearest of
        *types* it opens, else after them if it opens files at all and the user
        sees it, else nowhere."""
        if entry.id == default:
            return -1
        matches = [types.index(m) for m in entry.mime_types if m in types]
        if matches:
            return min(matches)
        if entry.opens_files and not entry.no_display and not entry.is_url_handler:
            return len(types)
        return None

    ranked = [(r, e.name.casefold(), e) for e in entries.values() if (r := rank(e)) is not None]
    ranked.sort(key=lambda item: item[:2])
    return [App(id=e.id, name=e.name, is_default=e.id == default) for _, _, e in ranked]
