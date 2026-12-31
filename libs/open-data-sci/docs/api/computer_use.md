# Computer Use

In computer-use mode (`switch_mode(mode="computer_use")`), the agent works on the user's own desktop, outside its sandbox. It can open a workspace file or folder in one of the user's apps, for example a notebook it wrote in VS Code, and take screenshots of the screen to see what the user sees. On macOS and on a Linux desktop, `create_desktop_agent()` sets this up for you. Elsewhere, and when there's no display (e.g. over SSH), there is no computer-use mode.

## Tools

| Tool | What it does |
|------|--------------|
| `open_file_on_screen` | Opens a workspace file or folder in the app named by `app_id` (required). If that app can't open it, nothing opens and the agent gets the apps that can, as JSON (`app_id`, `name`), so it can call again with one. Paths outside the workspace are refused. |
| `list_desktop_windows` | Lists the windows on the screen as JSON (`window_id`, `app`, `title`). Not available on Linux, where the agent takes screenshots of the whole screen. |
| `take_screenshot` | Takes a screenshot of the screen, or of one window (`window_id`), for a stated `purpose`. The agent sees the image in a message after the tool step, scaled down so its longest side is at most 1568 px. |

`open_file_on_screen` and `take_screenshot` ask for approval through the agent's `BaseHumanApprovalManager` unless `request_approval=False` (default `True`). The model is told to set it to `False` only when the user asked for that action; nothing enforces this. The screenshot approval shows the agent's purpose, and warns that everything visible is sent to the model's provider. Like notebook mode, computer-use mode lasts across turns until `exit_computer_use_mode`.

Most providers accept images only in user messages, and a user message can't come between the results of one step's tool calls. So `take_screenshot` (like `view_image`, which every mode has) returns a short text result, and puts the image in a `ToolOutputMessage` (origin `tool`) in the agent's `ToolOutputQueue`. The agent's synchronization step delivers it right after the tool results, followed by finished background tasks and messages from other agents.

## Wiring

`create_computer_use_manager(screenshots_dir, operating_system)` returns the manager for that OS (see [`config.operating_system`](../guides/settings.md#reference)), or `None` when there's no desktop. Pass it as `Agent(computer_use_manager=...)`. The tools also need a workspace with a `local_directory`: only its files can be opened.

```python
from opendatasci.computer_use import create_computer_use_manager

agent = Agent(
    ...,
    computer_use_manager=create_computer_use_manager(
        Path("/tmp/my-screenshots"), config.operating_system
    ),
)
```

`create_desktop_agent()` keeps screenshots in the session's temporary folder, under `screenshots/`. The folder is readable only by the user, and not by other sessions' code.

You can also use a manager on its own:

```python
from pathlib import Path

from opendatasci import OpenDataSciConfig
from opendatasci.computer_use import AppNotFoundError, create_computer_use_manager

computer = create_computer_use_manager(
    Path("/tmp/my-screenshots"), OpenDataSciConfig().operating_system
)
apps = await computer.list_apps(Path("churn.ipynb"))  # the default app first
try:
    app = await computer.open_file(Path("churn.ipynb"), "code.desktop")
except AppNotFoundError as exc:
    print("Pick one of:", [app.id for app in exc.apps])
screenshot = await computer.take_screenshot()  # a PNG path
```

## Platforms

**Linux** (`LinuxComputerUseManager`). Apps are found the freedesktop way: the file's MIME type from shared-mime-info and its parent types, `.desktop` entries in the XDG data folders, and defaults from `mimeapps.list`. The list starts with the default app, then the apps registered for the type, then other apps that open files (e.g. code editors that only declare their own types). An app is started from its `Exec` line, without a shell, in its own session. Screenshots go through the `xdg-desktop-portal` Screenshot API over D-Bus, which works on Wayland and X11. GNOME asks once for permission. Windows can't be listed, so screenshots capture the whole screen.

**macOS** (`MacOSComputerUseManager`). Apps come from Launch Services (macOS 12 or later) and are opened with `open -b <bundle id>`. Windows are listed with `CGWindowListCopyWindowInfo`, and screenshots are taken with `screencapture`, which needs the Screen Recording permission for the terminal running OpenDataSci (System Settings > Privacy & Security).

## Other platforms

Subclass `BaseComputerUseManager` to support another platform. `open_file` and `take_screenshot` check their input and call your methods:

- `list_apps(path)`: the apps that can open the file, the default one first with `is_default=True`.
- `_open(path, app)`: open the file in an app from `list_apps`. Raise `ComputerUseError` if it fails.
- `list_windows()`: the windows on the screen. Raise `ComputerUseError` if the platform can't list them.
- `_capture(destination, window_id)`: save a PNG of the screen, or of a window from `list_windows`, at `destination`.

---

## Reference

::: opendatasci.computer_use.base.BaseComputerUseManager

::: opendatasci.computer_use.linux.LinuxComputerUseManager

::: opendatasci.computer_use.macos.MacOSComputerUseManager

::: opendatasci.computer_use.base.App

::: opendatasci.computer_use.base.Window

::: opendatasci.computer_use.base.ComputerUseError

::: opendatasci.computer_use.base.AppNotFoundError

::: opendatasci.computer_use.base.choose_app

::: opendatasci.computer_use.factory.create_computer_use_manager

::: opendatasci.tools.base.ToolOutputQueue
