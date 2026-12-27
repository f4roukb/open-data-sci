def install_command(extra: str) -> str:
    """The command that installs OpenDataSci with *extra*."""
    return f"pip install 'open-data-sci[{extra}]'"
