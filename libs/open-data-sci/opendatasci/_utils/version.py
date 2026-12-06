import importlib.metadata


def package_version() -> str:
    """The installed version of the ``open-data-sci`` package, or ``"unknown"``."""
    try:
        return importlib.metadata.version("open-data-sci")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"
