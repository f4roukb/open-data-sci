"""Computer use on macOS: apps from Launch Services, screenshots from ``screencapture``.

Launch Services and the window list are reached through JavaScript for
Automation (``osascript -l JavaScript``), which comes with macOS, so nothing
needs installing. Paths are passed to the scripts as arguments, never written
into them.
"""

import asyncio
import json
from pathlib import Path

from opendatasci.computer_use.base import App, BaseComputerUseManager, ComputerUseError, Window

# The apps Launch Services says can open argv[0] (macOS 12 or later).
_APPS_SCRIPT = """
ObjC.import('AppKit');
function run(argv) {
  const workspace = $.NSWorkspace.sharedWorkspace;
  const file = $.NSURL.fileURLWithPath(argv[0]);
  const fallback = workspace.URLForApplicationToOpenURL(file);
  const defaultPath = fallback.isNil() ? null : ObjC.unwrap(fallback.path);
  const urls = workspace.URLsForApplicationsToOpenURL(file);
  const apps = [];
  for (let i = 0; i < urls.count; i++) {
    const url = urls.objectAtIndex(i);
    const bundle = $.NSBundle.bundleWithURL(url);
    const id = ObjC.unwrap(bundle.bundleIdentifier);
    if (!id) continue;
    const name = ObjC.unwrap(bundle.objectForInfoDictionaryKey('CFBundleDisplayName'))
      || ObjC.unwrap(bundle.objectForInfoDictionaryKey('CFBundleName'))
      || ObjC.unwrap(url.URLByDeletingPathExtension.lastPathComponent);
    apps.push({id: id, name: name, is_default: ObjC.unwrap(url.path) === defaultPath});
  }
  return JSON.stringify(apps);
}
"""

# The windows on screen, desktop excluded (kCGWindowListOptionOnScreenOnly |
# kCGWindowListExcludeDesktopElements), in the apps' own layer. Their titles need
# the Screen Recording permission.
_WINDOWS_SCRIPT = """
ObjC.import('CoreGraphics');
function run() {
  const windows = ObjC.deepUnwrap(ObjC.castRefToObject($.CGWindowListCopyWindowInfo(17, 0))) || [];
  return JSON.stringify(windows
    .filter(w => w.kCGWindowLayer === 0)
    .map(w => ({id: String(w.kCGWindowNumber), app: w.kCGWindowOwnerName || '', title: w.kCGWindowName || ''})));
}
"""


class MacOSComputerUseManager(BaseComputerUseManager):
    """Opens files in the apps Launch Services lists for them, and captures the
    screen or a window.

    Screenshots need the Screen Recording permission, given in System Settings to
    the app OpenDataSci runs in (e.g. the terminal); without it, macOS captures
    only the desktop.
    """

    async def list_apps(self, path: Path) -> list[App]:
        # An app installed twice is listed twice: keep its first copy.
        apps: dict[str, App] = {}
        for found in json.loads(await _jxa(_APPS_SCRIPT, str(path))):
            app = App.model_validate(found)
            apps.setdefault(app.id, app)
        return sorted(apps.values(), key=lambda app: not app.is_default)

    async def _open(self, path: Path, app: App) -> None:
        await _run("open", "-b", app.id, str(path))

    async def list_windows(self) -> list[Window]:
        return [Window.model_validate(window) for window in json.loads(await _jxa(_WINDOWS_SCRIPT))]

    async def _capture(self, destination: Path, window_id: str | None) -> None:
        window = ["-o", "-l", window_id] if window_id is not None else []
        await _run("screencapture", "-x", *window, str(destination))


async def _jxa(script: str, *args: str) -> str:
    return await _run("osascript", "-l", "JavaScript", "-e", script, *args)


async def _run(*argv: str) -> str:
    """Run *argv* and return its output.

    Raises:
        ComputerUseError: If it can't run or fails.
    """
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
    except OSError as exc:
        raise ComputerUseError(f"Couldn't run {argv[0]}: {exc}") from exc
    stdout, stderr = await process.communicate()
    if process.returncode != 0:
        raise ComputerUseError(f"{argv[0]} failed: {stderr.decode(errors='replace').strip()}")
    return stdout.decode()
