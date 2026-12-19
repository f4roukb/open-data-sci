"""The ``opendatasci`` command."""

import sys

from opendatasci._utils.package_extras_utils import install_command


def main() -> None:
    """Run the terminal app, or say how to install it: its packages are an extra."""
    try:
        from opendatasci._tui.app import main as run
    except ModuleNotFoundError as exc:
        sys.exit(f"The terminal app needs {exc.name!r}. Run: {install_command('tui')}")
    run()
