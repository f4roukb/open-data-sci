import fcntl
import glob
import os
import sys
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path


def _interpreter_startup_paths() -> list[str]:
    """Directories the sandboxed Python interpreter must be able to read to start
    up at all: its install prefix(es) and its own binary's directory. Covers
    venvs whose base interpreter (``sys.base_prefix``) lives somewhere other
    than the venv itself (``sys.prefix``), e.g. pyenv/uv-managed venvs."""
    return [sys.prefix, sys.base_prefix, os.path.dirname(sys.executable)]


def _is_within(parent: str, path: str) -> bool:
    """True if *path* is *parent* itself or lives somewhere underneath it."""
    return path == parent or path.startswith(parent + os.sep)


def _corridor_deny_paths(root: str, keep_paths: list[str]) -> list[str]:
    """Deny-read paths for everything under *root* except a minimal corridor
    down to each already-resolved path in *keep_paths*.

    Rather than exempting *root* wholesale — which could also expose
    unrelated sensitive data living next to a keep target (e.g.
    ``~/.local/share/keyrings`` beside ``~/.local/share/uv``) — this walks
    from *root* down to each keep target and denies every sibling
    encountered along the way, so only the exact path to the keep target
    opens up.
    """
    relevant_keep_paths = [keep for keep in keep_paths if _is_within(root, keep)]
    deny_paths: list[str] = []

    def collect_denials(path: str) -> None:
        if any(_is_within(keep, path) for keep in relevant_keep_paths):
            return  # path is a keep target, or lives under one: fully readable
        if not any(_is_within(path, keep) for keep in relevant_keep_paths):
            deny_paths.append(path)  # unrelated to every keep target: deny outright
            return
        try:  # an ancestor of some keep target: recurse, denying its other children
            children = os.listdir(path)
        except OSError:
            return
        for child in children:
            collect_denials(os.path.join(path, child))

    collect_denials(root)
    return deny_paths


def find_maybe_sensitive_paths(python_executable: Path | None = None) -> list[str]:
    """Host locations that might be sensitive, identified heuristically by
    naming convention — not a confirmed or exhaustive list of credential
    stores.

    Denies every top-level dotfile/dotdir directly under the home directory
    by naming convention — ``~/.ssh``, ``~/.aws``, ``~/.netrc``,
    ``~/.config`` (and everything under it), etc. — so it also catches
    credential stores we haven't explicitly enumerated. Only reaches one
    level deep (``~/.foo``, not ``~/projects/.env``). Also covers a few
    macOS locations that don't follow the dotfile convention: Keychain,
    and WebKit/browser cookie jars under ``~/Library``.

    Never denies a path the sandboxed Python interpreter needs to start up
    (see :func:`_interpreter_startup_paths`), even one living under an
    otherwise-denied dotdir (pyenv/uv/rye commonly install interpreters
    under e.g. ``~/.local`` or ``~/.pyenv``), nor the virtual environment of
    *python_executable* (``<env>/bin/python``), the interpreter the sandbox
    runs instead of the host's, such as the desktop Python environment in
    ``~/.opendatasci``.
    """
    home = os.path.realpath(os.path.expanduser("~"))
    candidate_paths: list[str] = []
    candidate_paths.extend(glob.glob(os.path.join(home, ".*")))

    # macOS Keychain: the platform's primary credential store. Not a dotfile
    # (lives under ``~/Library``), so the glob above never reaches it.
    candidate_paths.append(os.path.join(home, "Library", "Keychains"))

    # macOS browser/WebKit cookie jars, which commonly hold live session
    # tokens and likewise live outside ``~/Library``'s non-dot prefix.
    candidate_paths.append(os.path.join(home, "Library", "Cookies"))
    candidate_paths.append(os.path.join(home, "Library", "HTTPStorages"))

    startup_paths = _interpreter_startup_paths()
    if python_executable is not None:
        startup_paths.append(str(Path(python_executable).parent.parent))
    interpreter_paths = [os.path.realpath(path) for path in startup_paths]

    maybe_sensitive_paths: list[str] = []
    for candidate in candidate_paths:
        if not os.path.exists(candidate):
            continue
        resolved = os.path.realpath(candidate)
        if any(_is_within(resolved, keep) for keep in interpreter_paths):
            maybe_sensitive_paths.extend(_corridor_deny_paths(resolved, interpreter_paths))
        else:
            maybe_sensitive_paths.append(resolved)

    return maybe_sensitive_paths


def atomic_write(path: Path, content: bytes, *, new_file_mode: int = 0o600) -> None:
    """Replace *path* with *content*, so readers never see a partial write.

    The content goes to a dot-prefixed temporary file next to *path* first
    (readers listing the folder can skip names starting with a dot), which is
    then renamed over it. An existing file keeps its permissions; a new one
    gets *new_file_mode*. Missing parent folders are created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = path.stat().st_mode & 0o7777 if path.exists() else new_file_mode
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


@contextmanager
def locked(lock_file: Path) -> Iterator[None]:
    """Hold an exclusive lock on *lock_file*, across processes, for the block."""
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_file, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def opendatasci_home_dir() -> Path:
    """The user's own OpenDataSci state, kept across sessions and workspaces."""
    return Path.home() / ".opendatasci"


# Where each kind of temporary data goes, relative to its temp folder.
# Shared by every process (opendatasci_temp_dir):
AGENT_MESSAGING_DIR = Path("agent_messaging")
# Per desktop session (desktop_session_temp_dir), or shared in cloud mode:
SANDBOXES_DIR = Path("sandboxes")
IMAGE_PREVIEWS_DIR = Path("image_previews")
WORKER_OUTPUTS_DIR = Path("outputs") / "workers"


def opendatasci_temp_dir() -> Path:
    """The folder for temporary data shared by every OpenDataSci process on this
    machine (agent messaging), under the system temp directory. Created if missing."""
    path = Path(tempfile.gettempdir()) / "opendatasci"
    path.mkdir(exist_ok=True)
    return path


@cache
def desktop_session_id() -> str:
    """A short random ID for this desktop session (this process), created on first use."""
    return uuid.uuid4().hex[:8]


def desktop_session_temp_dir() -> Path:
    """The folder for this desktop session's own temporary data (sandbox session
    folders, image previews, worker outputs), so that sessions don't mix theirs:
    ``<tmp>/opendatasci-<desktop_session_id>``. Created if missing."""
    path = Path(tempfile.gettempdir()) / f"opendatasci-{desktop_session_id()}"
    path.mkdir(exist_ok=True)
    return path
