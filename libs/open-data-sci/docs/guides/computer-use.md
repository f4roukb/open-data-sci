# Computer use

On your own computer, the agent can open its work in your apps, such as a notebook in VS Code, and take screenshots to see what you see. Just ask: "open the chart", or "does the notebook look right in VS Code?".

It does this in [computer-use mode](tools.md#modes), which it enters by itself. Desktop agents have it on macOS, and on Linux with a graphical desktop. It can't click or type.

## What it asks you

The agent asks for your [approval](questions-and-approvals.md) before it opens an app or takes a screenshot, unless you asked for that very thing. The model decides whether you did.

!!! warning "Screenshots go to your model provider"
    Everything visible on the screen is sent. Close what you don't want to share.

It can open only the workspace's files. The app it opens is outside the [sandbox](sandbox-limits.md), and runs with your permissions.

To take this mode away, [turn off](tools.md#turn-tools-off) its tools: `open_file_on_screen`, `list_desktop_windows` and `take_screenshot`.

## Set it up

| | Linux | macOS |
|---|---|---|
| Needs | A desktop with the `xdg-desktop-portal` service, on Wayland or X11 | macOS 12 or later |
| Permission | GNOME asks once | Allow Screen Recording for your terminal, in System Settings > Privacy & Security |
| Screenshots | The whole screen | The whole screen, or one window |

Screenshots are saved in the session's temporary folder, which only you can read.

## Use it from your code

```python
from pathlib import Path

from opendatasci import OpenDataSciConfig
from opendatasci.computer_use import create_computer_use_manager


async def open_in_default_app(file: Path, screenshots_dir: Path) -> str | None:
    """Open *file* in its default app, and return the app's name."""
    computer = create_computer_use_manager(
        screenshots_dir, OpenDataSciConfig().operating_system
    )
    if computer is None:  # no screen here
        return None
    apps = await computer.list_apps(file)  # the default app first
    if not apps:
        return None
    app = await computer.open_file(file, apps[0].id)
    return app.name
```

`take_screenshot` returns the path of a new PNG file.

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) has computer-use mode if you give it a manager as `computer_use_manager`, and a workspace on this machine.

## Support another system

Subclass `BaseComputerUseManager`. It checks what is asked and keeps the screenshots, and you write four methods:

| Method | What it does |
|---|---|
| `list_apps` | Lists the apps that can open a file, the default one first |
| `_open` | Opens a file in one of them |
| `list_windows` | Lists the windows on the screen |
| `_capture` | Saves a PNG of the screen, or of one window |

Raise `ComputerUseError` for what the system can't do. The agent is told why.

## Reference

::: opendatasci.computer_use.create_computer_use_manager

::: opendatasci.computer_use.BaseComputerUseManager

::: opendatasci.computer_use.LinuxComputerUseManager
    options:
      members: false

::: opendatasci.computer_use.MacOSComputerUseManager
    options:
      members: false

::: opendatasci.computer_use.App

::: opendatasci.computer_use.Window

::: opendatasci.computer_use.choose_app

::: opendatasci.computer_use.ComputerUseError

::: opendatasci.computer_use.AppNotFoundError
