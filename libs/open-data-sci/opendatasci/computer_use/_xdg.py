"""The apps that can open a file on a Linux desktop, from the freedesktop.org standards.

- A file's type comes from the shared MIME-info database (``mime/globs2``), and
  its parent types from ``mime/subclasses``.
- Apps are the desktop entries (``applications/*.desktop``): what they open is
  in ``MimeType``, how to start them in ``Exec``.
- Default apps are in ``mimeapps.list`` files.

Every folder comes from the ``XDG_*`` variables, as the specifications say.
"""

import fnmatch
import os
import re
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path

_DIRECTORY_TYPE = "inode/directory"
_TEXT_TYPE = "text/plain"
_BINARY_TYPE = "application/octet-stream"
_SNIFF_BYTES = 4096
# Exec field codes for the files to open: one file (%f, %u) or several (%F, %U).
_FILE_CODES = frozenset("fFuU")
_FIELD_CODE = re.compile(r"%(.)")
# Escapes of the desktop entry "string" type, undone before Exec's own quoting.
_STRING_ESCAPE = re.compile(r"\\([sntr\\])")
_STRING_ESCAPES = {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}


def _env_dirs(name: str, default: str) -> list[Path]:
    return [Path(d) for d in (os.environ.get(name) or default).split(":") if d]


def _data_dirs() -> list[Path]:
    """The user's data folder, then the system's, most important first."""
    home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return [Path(home), *_env_dirs("XDG_DATA_DIRS", "/usr/local/share:/usr/share")]


def _config_dirs() -> list[Path]:
    home = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return [Path(home), *_env_dirs("XDG_CONFIG_DIRS", "/etc/xdg")]


def _current_desktops() -> list[str]:
    return [d for d in os.environ.get("XDG_CURRENT_DESKTOP", "").split(":") if d]


def _read_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []


def _read_group(path: Path, group: str) -> dict[str, str]:
    """The ``key=value`` entries of ``[group]`` in the INI-like file *path*."""
    entries: dict[str, str] = {}
    current = None
    for line in _read_lines(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            current = line[1:-1] if line.endswith("]") else None
        elif current == group and "=" in line:
            key, value = line.split("=", 1)
            entries.setdefault(key.strip(), value.strip())
    return entries


def _list(value: str) -> list[str]:
    return [item for item in value.split(";") if item]


# ---------------------------------------------------------------------------
# File types
# ---------------------------------------------------------------------------


def file_type(path: Path) -> str:
    """The MIME type of *path*: from its name, else plain text or binary data."""
    if path.is_dir():
        return _DIRECTORY_TYPE
    best: tuple[int, int, str] | None = None
    for data_dir in _data_dirs():
        for line in _read_lines(data_dir / "mime" / "globs2"):
            if line.startswith("#") or line.count(":") < 2:
                continue
            weight, mime, glob, *flags = line.split(":")
            case_sensitive = "cs" in ",".join(flags).split(",")
            name, pattern = (
                (path.name, glob) if case_sensitive else (path.name.lower(), glob.lower())
            )
            if not weight.isdigit() or not fnmatch.fnmatchcase(name, pattern):
                continue
            candidate = (int(weight), len(glob), mime)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is not None:
        return best[2]
    return _TEXT_TYPE if _looks_like_text(path) else _BINARY_TYPE


def _looks_like_text(path: Path) -> bool:
    try:
        with path.open("rb") as file:
            head = file.read(_SNIFF_BYTES)
    except OSError:
        return False
    return b"\x00" not in head


def parent_types(mime: str) -> list[str]:
    """The types *mime* is a kind of, nearest first. Every text type, and so
    everything that is one, is plain text."""
    parents: dict[str, list[str]] = {}
    for data_dir in _data_dirs():
        for line in _read_lines(data_dir / "mime" / "subclasses"):
            child, _, parent = line.strip().partition(" ")
            if parent:
                parents.setdefault(child, []).append(parent)
    found: list[str] = []
    queue = [mime]
    while queue:
        for parent in parents.get(queue.pop(0), []):
            if parent not in found and parent != mime:
                found.append(parent)
                queue.append(parent)
    is_text = any(t.startswith("text/") for t in [mime, *found])
    if is_text and mime != _TEXT_TYPE and _TEXT_TYPE not in found:
        found.append(_TEXT_TYPE)
    return found


# ---------------------------------------------------------------------------
# Apps
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DesktopEntry:
    """An app's desktop entry, as needed to list and start it."""

    id: str
    path: Path
    name: str
    exec: str
    mime_types: tuple[str, ...]
    icon: str
    working_dir: str
    no_display: bool

    @property
    def opens_files(self) -> bool:
        """Whether its command takes files to open."""
        return any(code in _FILE_CODES for code in _FIELD_CODE.findall(self.exec))

    @property
    def is_url_handler(self) -> bool:
        """Whether it only handles links of its own (``x-scheme-handler/...``)."""
        return bool(self.mime_types) and all(
            mime.startswith("x-scheme-handler/") for mime in self.mime_types
        )


def desktop_entries() -> dict[str, DesktopEntry]:
    """The apps that can be started on this desktop, by desktop entry ID. An ID
    in the user's data folder replaces the same ID in the system's."""
    entries: dict[str, DesktopEntry] = {}
    for data_dir in _data_dirs():
        applications = data_dir / "applications"
        if not applications.is_dir():
            continue
        for path in sorted(applications.rglob("*.desktop")):
            entry_id = "-".join(path.relative_to(applications).parts)
            if entry_id in entries:
                continue
            entry = _read_entry(entry_id, path)
            if entry is not None:
                entries[entry_id] = entry
    return entries


def _read_entry(entry_id: str, path: Path) -> DesktopEntry | None:
    """*path*'s app, or ``None`` when it isn't one that can be started here."""
    keys = _read_group(path, "Desktop Entry")
    if (
        keys.get("Type") != "Application"
        or keys.get("Hidden") == "true"
        or keys.get("Terminal") == "true"
        or not keys.get("Exec")
        or not _shown_here(keys)
        or not _installed(keys.get("TryExec", ""))
    ):
        return None
    return DesktopEntry(
        id=entry_id,
        path=path,
        name=keys.get("Name") or entry_id.removesuffix(".desktop"),
        exec=keys["Exec"],
        mime_types=tuple(_list(keys.get("MimeType", ""))),
        icon=keys.get("Icon", ""),
        working_dir=keys.get("Path", ""),
        no_display=keys.get("NoDisplay") == "true",
    )


def _shown_here(keys: dict[str, str]) -> bool:
    desktops = set(_current_desktops())
    only = set(_list(keys.get("OnlyShowIn", "")))
    if only and not only & desktops:
        return False
    return not set(_list(keys.get("NotShowIn", ""))) & desktops


def _installed(try_exec: str) -> bool:
    if not try_exec:
        return True
    if os.path.isabs(try_exec):
        return os.access(try_exec, os.X_OK)
    return shutil.which(try_exec) is not None


# ---------------------------------------------------------------------------
# Default apps
# ---------------------------------------------------------------------------


def _mimeapps_files() -> list[Path]:
    """Every ``mimeapps.list``, most important first: the user's configuration,
    the system's, then the apps' own; in each folder, this desktop's own list
    before the common one. The old ``defaults.list`` come last."""
    names = [f"{desktop.lower()}-mimeapps.list" for desktop in _current_desktops()]
    names.append("mimeapps.list")
    folders = [*_config_dirs(), *(data_dir / "applications" for data_dir in _data_dirs())]
    files = [folder / name for folder in folders for name in names]
    files.extend(data_dir / "applications" / "defaults.list" for data_dir in _data_dirs())
    return files


def default_app_id(types: list[str], installed: dict[str, DesktopEntry]) -> str | None:
    """The default app of the first of *types* to have an installed one."""
    files = [_read_group(path, "Default Applications") for path in _mimeapps_files()]
    for mime in types:
        for defaults in files:
            for entry_id in _list(defaults.get(mime, "")):
                if entry_id in installed:
                    return entry_id
    return None


# ---------------------------------------------------------------------------
# Starting an app
# ---------------------------------------------------------------------------


def exec_argv(entry: DesktopEntry, path: Path) -> list[str]:
    """The command that opens *path* with *entry*, from its ``Exec`` key.

    Raises:
        ValueError: If ``Exec`` is malformed (e.g. an unclosed quote).
    """
    tokens = shlex.split(_STRING_ESCAPE.sub(lambda m: _STRING_ESCAPES[m[1]], entry.exec))
    argv: list[str] = []
    file_given = False
    for token in tokens:
        if token == "%i":
            argv.extend(["--icon", entry.icon] if entry.icon else [])
            continue

        def expand(match: re.Match[str]) -> str:
            nonlocal file_given
            code = match[1]
            if code in _FILE_CODES:
                file_given = True
                return str(path)
            return {"c": entry.name, "k": str(entry.path), "%": "%"}.get(code, "")

        expanded = _FIELD_CODE.sub(expand, token)
        if expanded or "%" not in token:
            argv.append(expanded)
    if not file_given:
        argv.append(str(path))
    return argv
