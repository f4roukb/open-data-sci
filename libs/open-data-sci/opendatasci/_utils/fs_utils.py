import errno
import glob
import os
import re
import stat
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def _interpreter_startup_paths() -> list[str]:
    """Directories the sandboxed Python interpreter must be able to read to start
    up at all: its install prefix(es) and its own binary's directory. Covers
    venvs whose base interpreter (``sys.base_prefix``) lives somewhere other
    than the venv itself (``sys.prefix``), e.g. pyenv/uv-managed venvs."""
    return [sys.prefix, sys.base_prefix, os.path.dirname(sys.executable)]


def _links_followed(path: str) -> list[str]:
    """Every symbolic link followed to resolve *path*, its folders included, each
    as a path free of links but for its last part."""
    links: list[str] = []
    current = os.sep
    pending = path.split(os.sep)[::-1]
    while pending and len(links) < 40:  # the kernel's own limit, against loops
        step = os.path.normpath(os.path.join(current, pending.pop()))
        if not os.path.islink(step):
            current = step
            continue
        links.append(step)
        target = os.readlink(step)
        if os.path.isabs(target):
            current = os.sep
        pending.extend(target.split(os.sep)[::-1])
    return links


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
    ``~/.opendatasci``, nor the installation that environment was created from
    and the links leading to it, nor the existing folders in *readable*, such as
    the sandbox's own caches (:func:`sandbox_cache_dir`).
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
    links: list[str] = []
    if python_executable is not None:
        startup_paths.append(str(Path(python_executable).parent.parent))
        # A virtual environment's python is a link to the interpreter it was
        # created from, not necessarily the one the host runs on.
        startup_paths.append(str(Path(os.path.realpath(python_executable)).parent.parent))
        links = _links_followed(os.path.abspath(python_executable))
    startup_paths.extend(str(path) for path in readable)
    interpreter_paths = [*(os.path.realpath(path) for path in startup_paths), *links]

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
        _lock(lock.fileno())
        try:
            yield
        finally:
            _unlock(lock.fileno())


if sys.platform == "win32":

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                return
            except OSError as exc:  # it gives up after 10 seconds: keep waiting
                if exc.errno != errno.EDEADLK:
                    raise

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

    def _user_id() -> int:
        return 0  # every file's st_uid there; the temp folder is the user's own

else:

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)

    def _user_id() -> int:
        return os.getuid()


def opendatasci_home_dir() -> Path:
    """The user's own OpenDataSci state, kept across sessions and workspaces."""
    return Path.home() / ".opendatasci"


def sandbox_cache_dir() -> Path:
    """Where sandboxed code keeps its caches across sessions (downloaded models,
    Matplotlib's font cache, ...): the only folder outside the workspace it may
    write that outlives the session. Not created here."""
    return opendatasci_home_dir() / "cache"


# Where each kind of temporary data goes, relative to its temp folder.
# Shared by every session (opendatasci_temp_dir):
CROSS_SESSION_DIR = Path("cross_session")
AGENT_MESSAGING_DIR = CROSS_SESSION_DIR / "messaging"
SESSIONS_DIR = Path("sessions")  # one folder per session
# Per session (session_temp_dir):
WORKER_OUTPUTS_DIR = Path("outputs") / "workers"
SCREENSHOTS_DIR = Path("screenshots")
TOOL_RESULTS_DIR = Path("tool_results")  # what tools save, one folder per tool
TASK_UPDATES_INBOX_DIR = Path("inbox") / "task_updates"
TOOL_OUTPUTS_INBOX_DIR = Path("inbox") / "tool_outputs"  # one folder per agent

_SANDBOX_DIR_PREFIX = "sandbox-opendatasci-"
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]+")


def _private_dir(path: Path) -> Path:
    """*path*, a folder readable only by this user. Created if missing.

    Raises:
        PermissionError: If another user took the name.
    """
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != _user_id():
        raise PermissionError(f"{path} is not a folder of this user's: remove it")
    if stat.S_IMODE(info.st_mode) != 0o700:
        path.chmod(0o700)
    return path


def opendatasci_temp_dir() -> Path:
    """The folder of this user's temporary data on this machine, under the system
    temp directory, readable only by them. Created if missing.

    It holds what every session shares (agent messaging) and each session's own
    folder. Sandboxed code can write nothing in it (see
    :class:`~opendatasci.sandbox.desktop.DesktopSandboxPolicy`).

    Raises:
        PermissionError: If another user took the name.
    """
    return _private_dir(Path(tempfile.gettempdir()) / f"opendatasci-{_user_id()}")


def session_temp_dir(session_id: str) -> Path:
    """The folder for the temporary data (tool results, worker outputs, inboxes,
    ...) of session *session_id*, in :func:`opendatasci_temp_dir`. Created if missing.

    The agent and the workers of the session share it, and so does any process
    carrying the session on.

    Raises:
        ValueError: If *session_id* isn't a plain name (letters, digits, ``_``
            and ``-``).
        PermissionError: If another user took the name.
    """
    if not _SESSION_ID.fullmatch(session_id):
        raise ValueError(f"invalid session ID {session_id!r}")
    return _private_dir(_sessions_dir() / session_id)


def new_session_temp_dir() -> Path:
    """A new folder like :func:`session_temp_dir`'s, for what runs outside any session."""
    return Path(tempfile.mkdtemp(dir=_sessions_dir()))


def sessions_temp_dirs() -> list[Path]:
    """Every session's folder of this user's (see :func:`session_temp_dir`)."""
    return [path for path in _sessions_dir().iterdir() if _is_own_dir(path)]


def _sessions_dir() -> Path:
    return _private_dir(opendatasci_temp_dir() / SESSIONS_DIR)


def new_sandbox_temp_dir(session: str) -> Path:
    """A new folder for the files of a sandbox of the session whose folder is named
    *session*: next to :func:`opendatasci_temp_dir`, as sandboxed code writes there."""
    return Path(tempfile.mkdtemp(prefix=f"{_SANDBOX_DIR_PREFIX}{session}."))


def other_sandboxes_temp_dirs(session: str) -> list[Path]:
    """The folders of the sandboxes of this user's other sessions than *session*."""
    return [
        path
        for path in Path(tempfile.gettempdir()).glob(f"{_SANDBOX_DIR_PREFIX}*")
        if path.name.removeprefix(_SANDBOX_DIR_PREFIX).partition(".")[0] != session
        and _is_own_dir(path)
    ]


def _is_own_dir(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == _user_id()
