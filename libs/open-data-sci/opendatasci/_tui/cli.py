"""The ``opendatasci`` command."""


def main() -> None:
    """Run the terminal app."""
    from opendatasci._tui.app import main as run

    run()
