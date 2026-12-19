import fcntl
import glob
import hashlib
import json
import os
import stat
import sys
import tempfile
import uuid
from collections.abc import Iterator, Sequence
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


def find_maybe_sensitive_paths(
    python_executable: Path | None = None, readable: Sequence[Path] = ()
) -> list[str]:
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
    ``~/.opendatasci``, nor the existing folders in *readable*, such as the
    sandbox's own caches (:func:`sandbox_cache_dir`).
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
    startup_paths.extend(str(path) for path in readable)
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


def sandbox_cache_dir() -> Path:
    """Where sandboxed code keeps its caches across sessions (downloaded models,
    Matplotlib's font cache, ...): the only folder outside the workspace it may
    write that outlives the session. Not created here."""
    return opendatasci_home_dir() / "cache"


# Where each kind of temporary data goes, relative to its temp folder.
# Shared by every process (opendatasci_temp_dir):
AGENT_MESSAGING_DIR = Path("agent_messaging")
SESSIONS_DIR = Path("sessions")
# Per session (session_temp_dir):
SANDBOXES_DIR = Path("sandboxes")
WORKER_OUTPUTS_DIR = Path("outputs") / "workers"
SCREENSHOTS_DIR = Path("screenshots")
TOOL_RESULTS_DIR = Path("tool_results")  # what tools save, one folder per tool


def opendatasci_temp_dir() -> Path:
    """The folder of all this user's temporary data on this machine, under the
    system temp directory, readable only by them. Created if missing.

    Sandboxed code can't read it, but for its own session's folder (see
    :class:`~opendatasci.sandbox.desktop.DesktopSandboxPolicy`).

    Raises:
        PermissionError: If another user took the name.
    """
    path = Path(tempfile.gettempdir()) / f"opendatasci-{os.getuid()}"
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise PermissionError(f"{path} is not a folder of this user's: remove it")
    if stat.S_IMODE(info.st_mode) != 0o700:
        path.chmod(0o700)
    return path


def sessions_temp_dir() -> Path:
    """The folder holding every session's own (:func:`session_temp_dir`). Created if missing."""
    path = opendatasci_temp_dir() / SESSIONS_DIR
    path.mkdir(mode=0o700, exist_ok=True)
    return path


@cache
def _process_id() -> str:
    """A short random ID for this process, unlike its PID never used again."""
    return uuid.uuid4().hex[:8]


def session_temp_dir(tenant_id: str, session_id: str) -> Path:
    """The folder for the temporary data (tool results, worker outputs, sandbox
    folders, ...) of one tenant's session in this process. Created if missing.

    The agent and the workers of the session share it; no other session may read
    it. The IDs are hashed, as a caller may take them from a request: whatever
    they hold, two sessions never share a folder and none is outside
    :func:`sessions_temp_dir`.
    """
    key = hashlib.sha256(json.dumps([tenant_id, session_id]).encode()).hexdigest()[:32]
    path = sessions_temp_dir() / f"{_process_id()}-{key}"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def new_session_temp_dir() -> Path:
    """A new folder like :func:`session_temp_dir`'s, for what runs outside any session."""
    return Path(tempfile.mkdtemp(dir=sessions_temp_dir()))
