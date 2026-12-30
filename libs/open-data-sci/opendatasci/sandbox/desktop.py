"""SRT-backed sandboxes for OpenDataSci sessions.

Platform support: the underlying Sandbox Runtime only sandboxes on macOS and
Linux, and can't even be imported on Windows. There, code is NOT sandboxed: it
runs in plain subprocesses, as the user, through Git Bash
(:class:`WindowsUnsandboxedPolicy`). WSL2 is Linux, sandbox included.

Accelerator (GPU/NPU) passthrough is on by default (``gpu_access``) — see the
"Accelerator" section below for how it works on Linux and macOS and the
security tradeoff. Tested on native Linux and WSL2 with an NVIDIA GPU. On
Windows, nothing keeps code from the accelerators.

The module also holds :class:`DesktopIPythonSandbox`, the stateful sandbox:
one long-lived IPython interpreter (``_ipython_kernel.py``) wrapped by the same
:class:`DesktopSandboxPolicy` as :class:`DesktopSandbox`. It may write only the
workspace (``.opendatasci/`` excepted), reaches only the allowed domains, and
gets the GPU with ``gpu_access``. Cells and their outputs travel as JSON lines
over its stdin/stdout, which work through the sandbox on Linux and macOS,
unlike Jupyter's ZMQ sockets.
"""

import asyncio
import atexit
import itertools
import json
import logging
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import traceback
import warnings
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import IO, Any, AsyncIterator, Awaitable, Callable, Iterator, Sequence

from opendatasci._utils.accelerator_utils import discover_accelerator_devices
from opendatasci._utils.domain_utils import matches_domain
from opendatasci._utils.fs_utils import (
    CROSS_SESSION_DIR,
    find_maybe_sensitive_paths,
    new_sandbox_temp_dir,
    new_session_temp_dir,
    opendatasci_temp_dir,
    other_sandboxes_temp_dirs,
    sandbox_cache_dir,
    sessions_temp_dirs,
)
from opendatasci._utils.system_dependency_utils import (
    build_linux_install_command,
    build_macos_brew_install_command,
)
from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.python_env.base import NOT_SET_UP_MESSAGE, BasePythonEnv, PythonEnvSetupError
from opendatasci.sandbox.base import (
    PAYLOAD_SENTINEL,
    RUNNER_SCRIPT,
    BaseStatefulSandbox,
    BaseStatelessSandbox,
    BaseStatelessSandboxFactory,
    SandboxExecResult,
    StatefulExecResult,
    parse_runner_payload,
    runner_env,
)
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

if sys.platform != "win32":
    from sandbox_runtime import SandboxManager, SandboxRuntimeConfig
    from sandbox_runtime import manager as _runtime

__all__ = [
    "DesktopIPythonSandbox",
    "DesktopSandbox",
    "DesktopSandboxFactory",
    "DesktopSandboxPolicy",
    "WindowsUnsandboxedPolicy",
]

logger = logging.getLogger(__name__)

_DEFAULT_COMMAND_TIMEOUT = 43200  # 12 hours

# asyncio.StreamReader.readline()'s default 64KB-per-line buffer is fine for
# communicate()-style whole-output reads (no line splitting involved) but
# becomes a real constraint once execute_python() reads line-by-line to stream
# progress -- a single print() of an unformatted large object with no
# embedded newline could exceed it. Raised generously here; a pathological
# single line still longer than this degrades to an SRTError via execute_python()'s
# broad except-Exception fallback rather than hanging, which is an accepted
# (documented, not silently swallowed) edge case rather than something this
# handles specially.
_STDOUT_STREAM_LIMIT = 10 * 1024 * 1024  # 10 MB

# Install commands per platform, used to build an actionable error message when
# the native sandbox binaries (bwrap/socat/ripgrep) are missing. ``pip install``
# cannot provide these — they must come from the OS package manager.
_INSTALL_HINTS: dict[str, str] = {
    "macos": "brew install ripgrep",
    "linux": (
        "sudo apt-get install -y bubblewrap socat ripgrep  # Debian/Ubuntu\n"
        "  sudo dnf install -y bubblewrap socat ripgrep      # Fedora\n"
        "  sudo pacman -S --noconfirm bubblewrap socat ripgrep  # Arch"
    ),
    "windows": "winget install --id Git.Git -e",
}


def find_git_bash() -> Path | None:
    """Git for Windows' ``bash.exe``, or ``None`` when it isn't installed."""
    # Never the bash.exe on the PATH, which may be WSL's: its commands would
    # run in Linux, without the agent's Python environment.
    roots = [
        Path(folder) / "Git"
        for name in ("PROGRAMFILES", "PROGRAMFILES(X86)")
        if (folder := os.environ.get(name))
    ]
    if local := os.environ.get("LOCALAPPDATA"):
        roots.append(Path(local) / "Programs" / "Git")
    if git := shutil.which("git"):
        roots.extend(Path(git).parents[1:3])  # <root>/cmd or <root>/mingw64/bin
    for root in roots:
        bash = root / "bin" / "bash.exe"
        if bash.is_file():
            return bash
    return None


def check_sandbox_dependencies(operating_system: OperatingSystem | None) -> None:
    """Raise ``RuntimeError`` with actionable guidance if the sandbox cannot run.

    Call this as early as possible (e.g. at agent construction) so a missing
    system dependency surfaces immediately, rather than on the first sandboxed
    code execution deep into a session.
    """
    status = get_system_dependency_status(operating_system)
    if status.satisfied:
        return

    if not status.supported:
        raise RuntimeError(
            f"OpenDataSci's sandbox is not supported on platform '{status.platform}'. "
            "Only macOS, Linux and Windows are supported."
        )

    message = f"Missing required sandbox dependencies for {status.platform}: {status.description}."
    if status.manual_install_hint:
        message += f" Install with:\n  {status.manual_install_hint}"
    raise RuntimeError(message)


@dataclass(frozen=True)
class SystemDependencyStatus:
    """Non-raising snapshot of whether the sandbox's native OS dependencies are present.

    Used by the TUI's startup wizard to offer installing missing dependencies
    before the sandbox is ever constructed, rather than surfacing a
    ``RuntimeError`` mid-session. See :func:`check_sandbox_dependencies` for
    the raising counterpart used deeper in the stack.
    """

    satisfied: bool
    platform: str
    supported: bool
    description: str
    manual_install_hint: str | None


def get_system_dependency_status(
    operating_system: OperatingSystem | None,
) -> SystemDependencyStatus:
    """Return whether the host has everything the sandbox needs, without raising."""
    if operating_system is None:
        return SystemDependencyStatus(
            satisfied=False,
            platform=sys.platform,
            supported=False,
            description="",
            manual_install_hint=None,
        )
    if operating_system is OperatingSystem.WINDOWS:
        return SystemDependencyStatus(
            satisfied=find_git_bash() is not None,
            platform=operating_system,
            supported=True,
            description="Git for Windows, whose Git Bash runs commands",
            manual_install_hint=_INSTALL_HINTS[operating_system],
        )
    return SystemDependencyStatus(
        satisfied=SandboxManager.check_dependencies(),
        platform=operating_system,
        supported=True,
        description=(
            "ripgrep (rg)"
            if operating_system is OperatingSystem.MACOS
            else "ripgrep (rg), bubblewrap (bwrap), and socat"
        ),
        manual_install_hint=_INSTALL_HINTS[operating_system],
    )


def build_auto_install_command(platform: str) -> list[str] | None:
    """argv to auto-install the sandbox's missing dependencies on *platform*.

    Returns ``None`` when nothing can be driven automatically: the platform
    isn't macOS/Linux, Homebrew isn't installed on macOS, or no known package
    manager is on PATH on Linux — in every such case the caller should fall
    back to :class:`SystemDependencyStatus`'s ``manual_install_hint``.

    The actual package-manager detection is generic (see
    ``_utils.system_dependency_utils``); only the sandbox's specific package
    list per platform lives here. Homebrew is invoked without ``sudo`` (it
    refuses to run as root); the Linux managers all require it, so the caller
    must run this in a real terminal (not with output captured) so ``sudo``
    can prompt for a password the normal, secure way.
    """
    if platform == "macos":
        return build_macos_brew_install_command(["ripgrep"])
    if platform == "linux":
        return build_linux_install_command(["bubblewrap", "socat", "ripgrep"])
    return None


# Allowlist of host environment variables propagated into the sandboxed
# subprocess. The host env carries secrets (API keys, DB URLs, cloud creds);
# model-generated code runs via ``exec`` inside the runner and could otherwise
# read and exfiltrate them through the workspace. Only variables needed for the
# interpreter, the sandbox wrapper (bwrap/sandbox-exec), and locale/temp
# resolution are forwarded.
_ENV_PASSTHROUGH: tuple[str, ...] = (
    # POSIX essentials
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "LANG",
    "LANGUAGE",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "TERM",
    "TMPDIR",
    "TEMP",
    "TMP",
    # Windows essentials
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "PATHEXT",
    "COMSPEC",
    "USERPROFILE",
    "PROCESSOR_ARCHITECTURE",
    "NUMBER_OF_PROCESSORS",
    "USERNAME",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
)


# ---------------------------------------------------------------------------
# Accelerator (GPU/NPU) passthrough
# ---------------------------------------------------------------------------
#
# Linux
#
# ``sandbox_runtime`` (0.2.x) unconditionally runs ``bwrap --dev /dev`` on
# Linux, which mounts only standard nodes (null, zero, random) and drops real
# accelerator devices (/dev/nvidia*, /dev/dri/*, /dev/accel/*) with no config
# knob to restore them, so with ``gpu_access`` we bind them ourselves. The cost:
# sandboxed code gets direct ioctl access to the host kernel's accelerator
# driver (a real CVE surface), and nothing limits how much of the device it uses.
#
# macOS
#
# The profile ``sandbox_runtime`` gives sandbox-exec has no knob for the GPU
# either, so with ``gpu_access`` the two rules Metal needs are added to it:
# opening Apple Silicon's GPU driver and reaching the service that compiles
# shaders. As on Linux, that exposes the kernel's GPU driver. Metal's shader
# caches stay read-only: every app of the user shares them, so code could tamper
# with what others run.
#
# Core ML needs three more to run a model on the Neural Engine, the ones
# Chromium gives its own Core ML process: opening the engine's driver (the
# second class is for chips with several engines), reaching its service, and
# letting that service read the compiled model, which is in the temp folder.

# The argument ``sandbox_runtime`` always gives bwrap on Linux after its own
# filesystem mounts: bwrap mounts in order, so what is added after it wins.
_MOUNTS_MARKER = "--dev /dev"


def _add_mounts(wrapped_command: str, bwrap_args: str) -> str:
    """*wrapped_command* with *bwrap_args* mounted over the runtime's own mounts."""
    return wrapped_command.replace(_MOUNTS_MARKER, f"{_MOUNTS_MARKER} {bwrap_args}", 1)


# A line of every profile ``sandbox_runtime`` generates, which rules can follow.
_PROFILE_MARKER = "(allow iokit-get-properties)"

_METAL_RULES = """
(allow iokit-open (iokit-user-client-class "AGXDeviceUserClient"))
(allow mach-lookup (global-name "com.apple.MTLCompilerService"))"""

_NEURAL_ENGINE_RULES = """
(allow iokit-open (iokit-user-client-class "H11ANEInDirectPathClient"))
(allow iokit-open (iokit-user-client-class "H1xANELoadBalancerDirectPathClient"))
(allow mach-lookup (global-name "com.apple.appleneuralengine"))
(allow file-issue-extension (require-all (extension-class "com.apple.app-sandbox.read") (subpath {temp_dir})))"""


def _expose_accelerators(
    wrapped_command: str, operating_system: OperatingSystem | None, temp_dir: Path
) -> str:
    """*wrapped_command*, whose temp folder is *temp_dir*, with access to this
    machine's GPU/NPU."""
    if operating_system is OperatingSystem.MACOS:
        return _allow_apple_accelerators(wrapped_command, temp_dir)
    return _inject_accelerator_devices(wrapped_command)


def _allow_apple_accelerators(wrapped_command: str, temp_dir: Path) -> str:
    """Let a wrapped sandbox-exec command use the Mac's GPU, through Metal, and
    its Neural Engine, through Core ML."""
    if _PROFILE_MARKER not in wrapped_command:
        logger.warning("No GPU/NPU access: the sandbox profile is not the expected one")
        return wrapped_command
    # The profile matches paths with symlinks resolved, as in /var -> /private/var.
    path = json.dumps(str(temp_dir.resolve()), ensure_ascii=False)
    rules = _METAL_RULES + _NEURAL_ENGINE_RULES.format(temp_dir=path)
    # The profile is in single quotes: write the path's own as shlex.quote does.
    rules = rules.replace("'", "'\"'\"'")
    return wrapped_command.replace(_PROFILE_MARKER, _PROFILE_MARKER + rules, 1)


def _inject_accelerator_devices(wrapped_command: str) -> str:
    """Append ``--dev-bind`` for discovered accelerator devices to a wrapped bwrap command.

    ``sandbox_runtime`` always emits a literal ``--dev /dev`` token on Linux
    (see the comment above), which this appends immediately after — bwrap
    applies bind mounts in argument order, so a later ``--dev-bind`` for a
    specific node inside ``/dev`` takes effect over the synthetic devtmpfs
    ``--dev`` created for that same path. If the sandbox isn't restricting
    anything (no ``--dev /dev`` in the command — e.g. no filesystem/network
    config was passed), the command is returned unchanged: an unrestricted
    bwrap already sees the real ``/dev``, and a raw (non-bwrap) command has
    nothing to inject into.
    """
    devices = discover_accelerator_devices()
    if not devices:
        return wrapped_command
    bind_args = " ".join(f"--dev-bind {shlex.quote(d)} {shlex.quote(d)}" for d in devices)
    return _add_mounts(wrapped_command, bind_args)


# ---------------------------------------------------------------------------
# Process-global manager lifecycle
# ---------------------------------------------------------------------------
#
# ``SandboxManager`` is module-level singleton state inside ``sandbox_runtime``:
# the network proxies and (on Linux) the network bridge are shared by every
# sandbox in the process. It must therefore be initialized exactly once per
# process and torn down only at process exit — a job the library already
# performs via its own ``atexit``/signal handlers. An individual session-scoped
# sandbox must never call ``SandboxManager.reset()``, or it would rip the shared
# infrastructure out from under its concurrently running siblings.
_manager_lock = asyncio.Lock()
_manager_initialized = False


async def _ensure_manager_initialized(config: "SandboxRuntimeConfig") -> None:
    """Initialize the global ``SandboxManager`` once per process (idempotent)."""
    global _manager_initialized
    if _manager_initialized:
        return
    async with _manager_lock:
        if _manager_initialized:
            return
        with _own_signal_handlers():
            await SandboxManager.initialize(config, sandbox_ask_callback=_record_blocked_host)
        # Runs before the runtime's own hook, registered earlier.
        atexit.register(_stop_network_bridge)
        _manager_initialized = True


def _stop_network_bridge() -> None:
    """Stop the ``socat`` processes that link sandboxes to the runtime's proxies (Linux).

    The runtime's exit hook waits for the first on an event loop that is gone by
    then, fails, and leaves the second running for good.
    """
    context = _runtime._manager_context
    if context is None or context.linux_bridge is None:
        return
    bridge = context.linux_bridge
    for process in (bridge.http_bridge_process, bridge.socks_bridge_process):
        with suppress(ProcessLookupError):
            process.terminate()
    for path in (bridge.http_socket_path, bridge.socks_socket_path):
        Path(path).unlink(missing_ok=True)


def _stop_on_signal(signum: int, _frame: FrameType | None) -> None:
    """Clean up, then let *signum* stop the process, as it does by default."""
    _stop_network_bridge()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


@contextmanager
def _own_signal_handlers() -> Iterator[None]:
    """Undo the signal handlers the runtime installs in the block: they stop its
    proxies but not the process, which would ignore Ctrl+C and SIGTERM.

    A signal that stops the process without running exit hooks cleans up first.
    """
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for signum, handler in before.items():
            if handler is signal.SIG_DFL:
                handler = _stop_on_signal
            if handler is not None:  # None: not installed from Python, so can't be put back
                signal.signal(signum, handler)


# ---------------------------------------------------------------------------
# Network: the domains sandboxed code may reach
# ---------------------------------------------------------------------------
#
# The runtime's proxies are process-global and check every request against
# the config the manager holds, so the allowlist is too: every sandbox in the
# process reaches the same domains. It starts as the domains the sandboxes are
# created with and grows as the user approves more (allow_domains); the
# manager is kept in step with update_config. A request to any other host is
# denied, and its host recorded for the runs in progress, so that each run can
# say what was blocked.

_allowed_domains: list[str] = []
# Stands in for an empty allowlist: the runtime routes code's requests through
# its filtering proxy only when some domain is allowed, and without the proxy a
# run can't report what was blocked. Reserved (RFC 2606): it never resolves.
_NO_DOMAIN = "nothing.invalid"
_blocked_hosts_by_run: dict[int, list[str]] = {}
_run_ids = itertools.count()


def _disallowed_domains(domains: Sequence[str]) -> list[str]:
    return [d for d in domains if not any(matches_domain(d, p) for p in _allowed_domains)]


async def _record_blocked_host(request: Any) -> bool:
    """The runtime's callback for a host no rule allows (a ``NetworkHostPattern``):
    note it for every run in progress, and deny it."""
    for hosts in _blocked_hosts_by_run.values():
        if request.host not in hosts:
            hosts.append(request.host)
    return False


@contextmanager
def _recording_blocked_hosts() -> Iterator[list[str]]:
    """The hosts denied while the block runs, in the order first tried. Runs
    overlapping in time each see the others' hosts too: the proxies can't tell
    which sandbox a request came from."""
    run = next(_run_ids)
    hosts: list[str] = []
    _blocked_hosts_by_run[run] = hosts
    try:
        yield hosts
    finally:
        del _blocked_hosts_by_run[run]


# ---------------------------------------------------------------------------
# Git: the user's identity, without the rest of their global config
# ---------------------------------------------------------------------------


async def _host_git_identity() -> dict[str, str]:
    """The ``name`` and ``email`` of the host's global git config, those that
    are set; empty without git. Read outside the sandbox, where it is hidden."""
    identity: dict[str, str] = {}
    for key in ("name", "email"):
        try:
            proc = await asyncio.create_subprocess_exec(
                "git", "config", "--global", "--get", f"user.{key}",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )  # fmt: skip
            stdout, _ = await proc.communicate()
        except OSError:
            return {}
        if proc.returncode == 0 and (value := stdout.decode(errors="replace").strip()):
            identity[key] = value
    return identity


def _git_config_value(value: str) -> str:
    """*value* as git config syntax: quoted when it has characters git would
    read otherwise."""
    if value == value.strip() and not any(c in value for c in '"\\;#\n'):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _listen_on_localhost(port: int) -> socket.socket:
    """A socket listening on the host's ``127.0.0.1:<port>``, inheritable by a
    subprocess. Raises ``OSError`` if the port is taken."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()
        listener.set_inheritable(True)
    except OSError:
        listener.close()
        raise
    return listener


def _base_sandbox_env() -> dict[str, str]:
    """Return a minimal, allowlisted copy of the host environment."""
    return {key: os.environ[key] for key in _ENV_PASSTHROUGH if key in os.environ}


def spawn_kwargs() -> dict[str, Any]:
    """Start a process in its own process group/session, so killing the group
    reaches the whole tree (shell → bwrap/sandbox-exec → python), not just the
    top-level shell, which would otherwise leak the sandbox and its python
    child as orphans."""
    if sys.platform != "win32":
        return {"start_new_session": True}
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}


async def terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the process's whole group (see :func:`spawn_kwargs`) and reap it, so
    no orphans or unreaped transports remain."""
    try:
        if sys.platform != "win32":
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:
            # Windows has no process groups to kill: taskkill follows the children.
            killer = await asyncio.create_subprocess_exec(
                "taskkill", "/F", "/T", "/PID", str(proc.pid),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )  # fmt: skip
            await killer.wait()
            if proc.returncode is None:
                proc.kill()
    except (ProcessLookupError, PermissionError):
        pass
    try:
        await proc.wait()
    except Exception:
        logger.exception("Failed to reap timed-out subprocess")


class DesktopSandboxPolicy:
    """What code in a desktop sandbox may reach, and how a command is put in it.

    Shared by every desktop sandbox, stateless or stateful, so they all apply
    the same rules. Its aim is to keep out only what the agent doesn't need:

    - Writes: the workspace (``.opendatasci/`` excepted), the system's temp
      folders (OpenDataSci's own excepted: it holds conversations, inboxes, ...
      which steer the agent), and the persistent cache folder
      (:func:`~opendatasci._utils.fs_utils.sandbox_cache_dir`).
    - Reads: everything but likely secrets (top-level dotfiles in the home
      folder, see :func:`~opendatasci._utils.fs_utils.find_maybe_sensitive_paths`)
      and, of OpenDataSci's temporary data, agent messaging and the other
      sessions', those there when a command starts. Tools whose configuration lives in those dotfiles
      are pointed elsewhere instead: caches to the cache folder, git to a
      config holding only the user's identity.
    - Network: only the allowed domains, which the user grows by approving
      more (:meth:`allow_domains`), the same for every sandbox in the process.
    - Servers may listen on localhost, for the user to open (see
      :meth:`DesktopSandbox.execute_command`'s ``expose_port``).

    Args:
        workspace_path: The workspace; ``None`` works in the sandbox's folder.
        session_temp_dir: The temp folder of the session the sandbox is for,
            which code may read. ``None`` makes a new one, deleted with the sandbox.
        python_executable: The interpreter code runs with; ``python3`` on the
            ``PATH`` is this one. Defaults to the host's own.
        gpu_access: Give code the machine's GPU/NPU (Linux and macOS).
        allowed_domains: Domains code may reach: host names, or
            ``*.example.com`` for subdomains. Added to the process's allowlist.
        operating_system: This machine's, which decides how the GPU/NPU is given.
    """

    controls_network = True

    def __init__(
        self,
        workspace_path: Path | None = None,
        *,
        python_executable: Path | None = None,
        gpu_access: bool = True,
        allowed_domains: Sequence[str] = (),
        session_temp_dir: Path | None = None,
        operating_system: OperatingSystem | None,
    ) -> None:
        self.workspace_path = workspace_path
        self.python_executable = python_executable or Path(sys.executable)
        self.gpu_access = gpu_access
        self.operating_system = operating_system
        self._owns_temp_dir = session_temp_dir is None
        self.session_temp_dir = session_temp_dir or new_session_temp_dir()
        self.session_dir = new_sandbox_temp_dir(self.session_temp_dir.name)
        self.working_dir = workspace_path or self.session_dir
        self.gitconfig_path = self.session_dir / "gitconfig"
        # Built on first use (see _filesystem_rules): it creates folders.
        self._filesystem: dict[str, list[str]] | None = None
        self.allow_domains(allowed_domains)

    async def prepare(self) -> None:
        """Set up the process-wide sandbox runtime, once per process, and the
        files code is pointed at (see :meth:`env`)."""
        await _ensure_manager_initialized(self.config())
        identity = await _host_git_identity()
        gitconfig = "".join(
            ["[user]\n", *(f"\t{k} = {_git_config_value(v)}\n" for k, v in identity.items())]
            if identity
            else []
        )
        await asyncio.to_thread(self.gitconfig_path.write_text, gitconfig)

    def allow_domains(self, domains: Sequence[str]) -> None:
        """Let code in every sandbox of the process reach *domains* from now on."""
        new = [d.lower() for d in domains if d.lower() not in _allowed_domains]
        if not new:
            return
        _allowed_domains.extend(dict.fromkeys(new))
        if _manager_initialized:
            SandboxManager.update_config(self.config())

    def disallowed_domains(self, domains: Sequence[str]) -> list[str]:
        """Those of *domains* code may not reach yet."""
        return _disallowed_domains(domains)

    async def wrap(self, command: str) -> str:
        """*command* wrapped in the sandbox, with the GPU/NPU when it has access."""
        # The runtime points TMPDIR at a folder of its own that doesn't exist.
        command = f"export TMPDIR={shlex.quote(str(self.session_dir))}; {command}"
        wrapped: str = await SandboxManager.wrap_with_sandbox(command, custom_config=self.config())
        if not self.gpu_access:
            return wrapped
        return _expose_accelerators(wrapped, self.operating_system, self.session_dir)

    async def spawn(self, wrapped: str, **kwargs: Any) -> asyncio.subprocess.Process:
        """Start *wrapped*, a shell command from :meth:`wrap`, in a process group
        of its own; *kwargs* are ``asyncio.create_subprocess_shell``'s."""
        # exec: without a shell in between, bwrap (--die-with-parent) stops the
        # command when this process ends, however it ends.
        return await asyncio.create_subprocess_shell(f"exec {wrapped}", **kwargs, **spawn_kwargs())

    def env(self) -> dict[str, str]:
        """The allowlisted host environment, with :attr:`python_executable`
        first on the ``PATH``, like an activated virtual environment, and tools
        pointed at folders the sandbox owns:

        - Temporary files go to the sandbox's folder, deleted with it.
        - Caches (Hugging Face, PyTorch, pip, Matplotlib, ...) go to the cache
          folder, kept across sessions, rather than the hidden ``~/.cache``.
        - Git reads a config with only the user's identity rather than the
          hidden ``~/.gitconfig``, which it can't run without, and fails rather
          than waiting for a password.
        """
        env = _base_sandbox_env()
        env["PATH"] = os.pathsep.join(
            filter(None, [str(self.python_executable.parent), env.get("PATH")])
        )
        for name in ("TMPDIR", "TEMP", "TMP"):
            env[name] = str(self.session_dir)
        cache = sandbox_cache_dir()
        env["XDG_CACHE_HOME"] = str(cache)
        env["MPLCONFIGDIR"] = str(cache / "matplotlib")
        env["GIT_CONFIG_GLOBAL"] = str(self.gitconfig_path)
        env["GIT_TERMINAL_PROMPT"] = "0"
        if self.gpu_access:
            # JAX would take 75% of the GPU's memory at once, leaving little to
            # other commands and to a notebook, which keeps what it took.
            env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        return env

    def config(self) -> "SandboxRuntimeConfig":
        """The runtime config: the filesystem rules and the allowed domains."""
        return SandboxRuntimeConfig(
            network={
                "allowed_domains": list(_allowed_domains) or [_NO_DOMAIN],
                "denied_domains": [],
                # macOS: lets a server bind localhost, where the user can open it.
                # Linux gives the sandbox its own network instead (see expose_port).
                "allow_local_binding": True,
            },
            filesystem=self._filesystem_rules(),
        )

    def remove(self) -> None:
        """Delete the sandbox's folder."""
        shutil.rmtree(self.session_dir, ignore_errors=True)
        if self._owns_temp_dir:
            shutil.rmtree(self.session_temp_dir, ignore_errors=True)

    def _hidden_temp_dirs(self) -> list[str]:
        """What to hide of OpenDataSci's temporary data, so that code reads no
        other session's nor agents' messages, as of when the command starts."""
        messaging = opendatasci_temp_dir() / CROSS_SESSION_DIR
        messaging.mkdir(mode=0o700, exist_ok=True)
        sessions = [p for p in sessions_temp_dirs() if p != self.session_temp_dir]
        sandboxes = other_sandboxes_temp_dirs(self.session_temp_dir.name)
        return [str(path) for path in (messaging, *sessions, *sandboxes)]

    def _filesystem_rules(self) -> dict[str, list[str]]:
        """Writable: the workspace, the temp folders and the cache folder, except
        ``.opendatasci/`` and OpenDataSci's own temp folder.

        The host keeps its internal state in both (sessions, plans, dataset
        knowledge), so sandboxed code must not change it. All that is temporary
        is in one folder, there from the start: Linux can't deny a path that
        doesn't exist yet, such as a later session's or a made-up one. Agent
        messaging and other sessions can't be read either. The cache folder, in
        ``~/.opendatasci`` next to secrets, is carved out of the hidden home
        dotfiles alone. Folders exist first because the runtime ignores rules
        for paths that don't exist.
        """
        hidden = self._hidden_temp_dirs()  # changes as sessions start
        if self._filesystem is None:
            self._filesystem = self._fixed_filesystem_rules()
        fixed = self._filesystem
        return {
            **fixed,
            "deny_read": [*fixed["deny_read"], *hidden],
            "deny_write": [*fixed["deny_write"], *hidden],
        }

    def _fixed_filesystem_rules(self) -> dict[str, list[str]]:
        deny_write = [str(opendatasci_temp_dir())]
        if self.workspace_path is not None:
            internal = self.workspace_path / OPENDATASCI_DIRNAME
            internal.mkdir(parents=True, exist_ok=True)
            deny_write.append(str(internal))
        cache = sandbox_cache_dir()
        cache.mkdir(parents=True, exist_ok=True)
        return {
            "deny_read": find_maybe_sensitive_paths(self.python_executable, readable=[cache]),
            "allow_write": [
                *dict.fromkeys([tempfile.gettempdir(), "/tmp"]),  # noqa: S108
                str(self.working_dir),
                str(self.session_dir),
                str(cache),
            ],
            "deny_write": deny_write,
        }


# What Git Bash is started with: the command comes in a variable, as quoting
# one on a Windows command line isn't reliable. Windows environments have no
# python3, and the one on the PATH may be a link to the Microsoft Store.
_GIT_BASH_SCRIPT = (
    'python3() { "$OPENDATASCI_PYTHON" "$@"; }; export -f python3; eval "$OPENDATASCI_COMMAND"'
)


class WindowsUnsandboxedPolicy(DesktopSandboxPolicy):
    """Windows' stand-in for the sandbox, which it doesn't have: commands run
    unrestricted, as the user who started OpenDataSci, through Git Bash.

    They can read and change whatever that user can and reach any site. They
    still get only the allowlisted environment variables, so no API keys.
    """

    controls_network = False

    async def prepare(self) -> None:
        """Nothing to set up."""

    def allow_domains(self, domains: Sequence[str]) -> None:
        """Nothing to allow: every domain can be reached."""

    def disallowed_domains(self, domains: Sequence[str]) -> list[str]:
        return []

    async def wrap(self, command: str) -> str:
        return command

    async def spawn(self, wrapped: str, **kwargs: Any) -> asyncio.subprocess.Process:
        bash = find_git_bash()
        if bash is None:
            raise RuntimeError(f"Git Bash not found. Install it with: {_INSTALL_HINTS['windows']}")
        env = {
            **kwargs.pop("env"),
            "OPENDATASCI_PYTHON": str(self.python_executable),
            "OPENDATASCI_COMMAND": wrapped,
        }
        return await asyncio.create_subprocess_exec(
            str(bash), "-c", _GIT_BASH_SCRIPT, env=env, **kwargs, **spawn_kwargs()
        )

    def env(self) -> dict[str, str]:
        env = super().env()
        del env["GIT_CONFIG_GLOBAL"]  # the user's own can be read
        env["PYTHONUTF8"] = "1"  # output is read as UTF-8, not Windows' default
        return env


def _new_policy(
    workspace_path: Path | None, *, operating_system: OperatingSystem | None, **kwargs: Any
) -> DesktopSandboxPolicy:
    """*operating_system*'s policy, from :class:`DesktopSandboxPolicy`'s arguments."""
    windows = operating_system is OperatingSystem.WINDOWS
    policy = WindowsUnsandboxedPolicy if windows else DesktopSandboxPolicy
    return policy(workspace_path, operating_system=operating_system, **kwargs)


class DesktopSandbox(BaseStatelessSandbox):
    """Session-scoped sandbox powered by Anthropic's Sandbox Runtime (SRT).

    Executes Python snippets and shell commands in an OS-level
    sandbox — no Docker or remote container is required. Every :meth:`execute_python`
    spins up a fresh interpreter with an empty namespace: no Python-level
    state (variables, results) carries over from one call to the next, even
    within the same instance. Only the workspace filesystem persists across
    calls. This keeps executions fully independent, so concurrent calls on
    the same instance (e.g. a foreground call racing a background one) run
    genuinely in parallel rather than serializing behind each other.
    What the code may reach is the :class:`DesktopSandboxPolicy`.

    The one-time bookkeeping (copying the runner and port-forwarder scripts,
    initializing the process-global ``SandboxManager``) is the only state that
    could otherwise race; :meth:`_ensure_initialized` guards it under its own
    small lock.

    Args:
        workspace_path: The workspace code runs in; ``None`` runs it in the
            sandbox's session folder.
        command_timeout: Maximum seconds one execution may run before it is
            killed. Defaults to 30 minutes.
        python_executable: The interpreter code runs with, first on the
            ``PATH`` as ``python3``. Defaults to the host's own.
        gpu_access: Give code the GPU/NPU (Linux and macOS).
        allowed_domains: Domains code may reach, added to the process's
            allowlist (see :class:`DesktopSandboxPolicy`); more with
            :meth:`allow_domains`. None by default.
        session_temp_dir: The session's temp folder (see :class:`DesktopSandboxPolicy`).
        operating_system: This machine's, e.g. the config's ``operating_system``.
    """

    def __init__(
        self,
        workspace_path: Path | None = None,
        *,
        command_timeout: int | None = None,
        python_executable: Path | None = None,
        gpu_access: bool = True,
        allowed_domains: Sequence[str] = (),
        session_temp_dir: Path | None = None,
        operating_system: OperatingSystem | None,
    ) -> None:
        self._policy = _new_policy(
            workspace_path,
            python_executable=python_executable,
            gpu_access=gpu_access,
            allowed_domains=allowed_domains,
            session_temp_dir=session_temp_dir,
            operating_system=operating_system,
        )
        self._command_timeout = (
            command_timeout if command_timeout is not None else _DEFAULT_COMMAND_TIMEOUT
        )
        self._runner_path = self._policy.session_dir / "runner.py"
        self._forwarder_path = self._policy.session_dir / "port_forwarder.py"
        self._initialized = False
        self._init_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Sandbox protocol
    # ------------------------------------------------------------------

    async def execute_python(
        self,
        code: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxExecResult:
        try:
            await self._ensure_initialized()

            workspace = str(self._policy.working_dir)
            env = {**self._policy.env(), **runner_env(code, workspace)}
            python = self._policy.python_executable
            command = f"{shlex.quote(str(python))} {shlex.quote(str(self._runner_path))}"
            wrapped = await self._policy.wrap(command)
            with _recording_blocked_hosts() as blocked:
                stdout_str, stderr_str, _ = await self._run_subprocess(
                    wrapped, env=env, cwd=workspace, on_stdout_line=on_stdout_line
                )

            payload = parse_runner_payload(stdout_str, stderr_str)
            result = SandboxExecResult.from_runner_payload(payload, code)
            result.blocked_domains = blocked
            return result
        except TimeoutError:
            error = f"TimeoutError: execution timed out after {self._command_timeout}s"
        except Exception as exc:
            error = f"SRTError: {exc}\n{traceback.format_exc()}"
        return SandboxExecResult(success=False, error=error, code=code)

    async def execute_command(
        self,
        command: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        expose_port: int | None = None,
    ) -> SandboxExecResult:
        """See :meth:`BaseStatelessSandbox.execute_command`.

        *expose_port*: on macOS the sandbox shares the host's network, and the
        server binds localhost itself, as on Windows, which has no sandbox. On Linux, where the sandbox has a network
        of its own, the host listens on ``127.0.0.1:<expose_port>`` and passes
        the socket in to ``_port_forwarder.py``, which relays each connection
        to the server: only that port crosses, and code still reaches only the
        allowed domains.
        """
        listener: socket.socket | None = None
        try:
            await self._ensure_initialized()

            sandboxed = command
            pass_fds: tuple[int, ...] = ()
            if expose_port is not None and self._policy.operating_system is OperatingSystem.LINUX:
                try:
                    listener = _listen_on_localhost(expose_port)
                except OSError:
                    error = f"Port {expose_port} is already in use on this machine; use another."
                    return SandboxExecResult(success=False, error=error, code=command)
                fd = listener.fileno()
                python = shlex.quote(str(self._policy.python_executable))
                forwarder = shlex.quote(str(self._forwarder_path))
                sandboxed = f"{python} -I {forwarder} {fd} {expose_port} & {command}"
                pass_fds = (fd,)

            wrapped = await self._policy.wrap(sandboxed)
            with _recording_blocked_hosts() as blocked:
                stdout, stderr, exit_code = await self._run_subprocess(
                    wrapped,
                    env=self._policy.env(),
                    cwd=str(self._policy.working_dir),
                    on_stdout_line=on_stdout_line,
                    pass_fds=pass_fds,
                )
            result = SandboxExecResult.from_cli(
                command, stdout=stdout, stderr=stderr, exit_code=exit_code
            )
            result.blocked_domains = blocked
            return result
        except TimeoutError:
            error = f"TimeoutError: command timed out after {self._command_timeout}s"
        except Exception as exc:
            error = f"SRTCLIError: {exc}"
        finally:
            if listener is not None:
                # Frees the port right away: the forwarder, which holds the socket
                # too, may still be exiting.
                with suppress(OSError):
                    listener.shutdown(socket.SHUT_RDWR)
                listener.close()
        return SandboxExecResult(success=False, error=error, code=command)

    @property
    def platform(self) -> str:
        match self._policy.operating_system:
            case OperatingSystem.WINDOWS:
                return "Windows (Git Bash)"
            case OperatingSystem.MACOS:
                return "macOS"
            case _:
                return "Linux"

    @property
    def can_expose_ports(self) -> bool:
        return True

    @property
    def controls_network(self) -> bool:
        return self._policy.controls_network

    def disallowed_domains(self, domains: Sequence[str]) -> list[str]:
        return self._policy.disallowed_domains(domains)

    async def allow_domains(self, domains: Sequence[str]) -> None:
        self._policy.allow_domains(domains)

    async def close(self) -> None:
        # The SandboxManager is a process-global singleton shared with every
        # concurrent sibling sandbox; tearing it down here would break them.
        # Its own atexit/signal handlers perform the single process-level
        # teardown. We own only our session directory.
        self._initialized = False
        self._policy.remove()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _ensure_initialized(self) -> None:
        # Concurrent execute_python()/execute_command() calls don't serialize, so this
        # one-time bookkeeping (runner copy + flag) guards its own first run.
        if self._initialized:
            return
        async with self._init_lock:
            if self._initialized:
                return
            await self._policy.prepare()
            shutil.copy2(RUNNER_SCRIPT, self._runner_path)
            shutil.copy2(_PORT_FORWARDER_SCRIPT, self._forwarder_path)
            self._initialized = True

    async def _run_subprocess(
        self,
        command: str,
        env: dict[str, str],
        cwd: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        pass_fds: tuple[int, ...] = (),
    ) -> tuple[str, str, int]:
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await self._policy.spawn(
                command,
                # Not the TUI's terminal: a prompting command would hang on it.
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                cwd=cwd,
                limit=_STDOUT_STREAM_LIMIT,
                pass_fds=pass_fds,
            )
            # Never None: both stdout and stderr are always requested as PIPE
            # above, so asyncio always attaches a StreamReader to each. Bound
            # to locals (rather than narrowed via `assert proc.stdout is not
            # None`) so the type-checker can see the non-None type inside the
            # nested closure below, which it can't infer through `proc.stdout`.
            assert proc.stdout is not None
            assert proc.stderr is not None
            proc_stdout, proc_stderr = proc.stdout, proc.stderr
            try:
                # stdout is drained line-by-line (forwarding each line to
                # on_stdout_line as it arrives, when given) while stderr is
                # drained in full in parallel via asyncio.gather -- reading
                # only one of the two pipes here would risk the classic
                # subprocess deadlock (the unread pipe fills and blocks the
                # child), which is exactly what proc.communicate() avoids
                # internally. The trailing proc.wait() ensures returncode is
                # populated, matching communicate()'s own guarantee; it's part
                # of the same timeout budget below, not an extra one, so total
                # time bound stays exactly self._command_timeout as before.
                async def _drain_and_wait() -> tuple[str, bytes]:
                    stdout_str, stderr_bytes = await asyncio.gather(
                        self._drain_stdout(proc_stdout, on_stdout_line),
                        proc_stderr.read(),
                    )
                    await proc.wait()
                    return stdout_str, stderr_bytes

                stdout_str, stderr_bytes = await asyncio.wait_for(
                    _drain_and_wait(), timeout=self._command_timeout
                )
            except asyncio.CancelledError:
                # Cancellation (e.g. via stop_task) throws in here without ever
                # raising TimeoutError, so without this handler the wrapped
                # subprocess (shell -> bwrap/sandbox-exec -> python) would be
                # orphaned rather than killed.
                await terminate_process_tree(proc)
                raise
            returncode = proc.returncode
            if returncode is None:
                # Should not happen after proc.wait(); surface it as a failure
                # rather than masking it as success (exit 0).
                logger.warning(
                    "Subprocess returncode is None after proc.wait(); treating as failure"
                )
                returncode = -1
            return (
                stdout_str.strip(),
                stderr_bytes.decode("utf-8", errors="replace").strip(),
                returncode,
            )
        except asyncio.TimeoutError:
            if proc is not None:
                await terminate_process_tree(proc)
            raise TimeoutError(f"Command timed out after {self._command_timeout}s: {command!r}")

    async def _drain_stdout(
        self,
        stream: asyncio.StreamReader,
        on_stdout_line: Callable[[str], Awaitable[None]] | None,
    ) -> str:
        """Read *stream* to EOF, forwarding each line to *on_stdout_line* as it
        arrives, and return the full decoded text (equivalent to what
        ``communicate()`` would have returned for stdout).

        Forwarding stops at the runner's PAYLOAD_SENTINEL-prefixed line (the
        terminal JSON payload, see ``parse_runner_payload``) -- that line is
        the result, not progress, so a caller streaming into an activity log
        never sees it as one more line of "output". For non-runner commands
        (``execute_command``) the sentinel never appears, so every line is
        forwarded when *on_stdout_line* is given.
        """
        chunks: list[str] = []
        payload_seen = False
        while True:
            raw_line = await stream.readline()
            if not raw_line:
                break
            text = raw_line.decode("utf-8", errors="replace")
            chunks.append(text)
            if payload_seen:
                continue
            if PAYLOAD_SENTINEL in text:
                payload_seen = True
            elif on_stdout_line is not None:
                stripped = text[:-1] if text.endswith("\n") else text
                if stripped:
                    await on_stdout_line(stripped)
        return "".join(chunks)

    def __del__(self) -> None:
        # Warn on un-closed sandboxes, but always reclaim the temp dir — it is
        # allocated unconditionally in __init__, so even a sandbox that was never
        # run (or never closed) must not leak it.
        if getattr(self, "_initialized", False):
            warnings.warn(
                f"{self.__class__.__name__} was not properly closed; always use DesktopSandboxFactory as a context manager",
                ResourceWarning,
                source=self,
            )
        policy = getattr(self, "_policy", None)
        if policy is not None:
            policy.remove()


async def sandbox_python(python_env: BasePythonEnv | None) -> Path | None:
    """The interpreter sandboxed code runs with (``None``: the host's own).

    Raises:
        PythonEnvSetupError: If *python_env* is not set up.
    """
    if python_env is None:
        return None
    # Building takes minutes and downloads gigabytes: the user opts in
    # during TUI setup (or calls ``python_env.ensure()``), never mid-run.
    if not await python_env.is_ready():
        raise PythonEnvSetupError(NOT_SET_UP_MESSAGE)
    return python_env.python_executable


class DesktopSandboxFactory(BaseStatelessSandboxFactory):
    """Factory that creates :class:`DesktopSandbox` instances as async context managers.

    Usage::

        factory = DesktopSandboxFactory(operating_system=config.operating_system)
        async with factory.create(workspace=str(path)) as sandbox:
            result = await sandbox.execute_python(code)
        # sandbox is closed here

    Args:
        command_timeout: Maximum seconds a single sandbox command may run
            before being killed.  Forwarded verbatim to every
            :class:`DesktopSandbox` created by :meth:`create`.
        python_env: Desktop Python environment to run code in. It must already
            be set up (:meth:`BasePythonEnv.ensure`): :meth:`create` never
            builds it. ``None`` runs code with the host's own interpreter.
        allowed_domains: Domains sandboxed code may reach (see
            :class:`DesktopSandboxPolicy`), e.g. the config's
            ``desktop.sandbox_allowed_domains``. None by default.
        gpu_access: Give sandboxed code the machine's GPU/NPU (Linux and macOS).
        operating_system: This machine's, e.g. the config's ``operating_system``.

    Raises:
        RuntimeError: From :meth:`create`, if the host is missing a required
            native dependency (bubblewrap/socat/ripgrep on Linux, ripgrep on
            macOS, Git for Windows on Windows) or the platform is unsupported.
        PythonEnvSetupError: From :meth:`create`, if *python_env* is not set up.
    """

    def __init__(
        self,
        *,
        command_timeout: int | None = None,
        python_env: BasePythonEnv | None = None,
        allowed_domains: Sequence[str] = (),
        gpu_access: bool = True,
        operating_system: OperatingSystem | None,
    ) -> None:
        self._command_timeout = command_timeout
        self._python_env = python_env
        self._allowed_domains = list(allowed_domains)
        self._gpu_access = gpu_access
        self._operating_system = operating_system

    @asynccontextmanager
    async def create(
        self, workspace: str | None = None, *, session_temp_dir: Path | None = None
    ) -> AsyncIterator[DesktopSandbox]:
        check_sandbox_dependencies(self._operating_system)
        python_executable = await sandbox_python(self._python_env)
        sandbox = DesktopSandbox(
            workspace_path=Path(workspace) if workspace is not None else None,
            command_timeout=self._command_timeout,
            python_executable=python_executable,
            gpu_access=self._gpu_access,
            allowed_domains=self._allowed_domains,
            session_temp_dir=session_temp_dir,
            operating_system=self._operating_system,
        )
        try:
            yield sandbox
        finally:
            await sandbox.close()


# --- Stateful sandbox: one long-lived IPython interpreter ---

_KERNEL_SCRIPT = Path(__file__).parent / "_ipython_kernel.py"
_PORT_FORWARDER_SCRIPT = Path(__file__).parent / "_port_forwarder.py"

# How long an interrupted cell may take to stop before the kernel is killed.
_INTERRUPT_GRACE_SECONDS = 5

# Largest single reply (all of a cell's outputs, figures included).
_REPLY_LIMIT_BYTES = 256 * 1024 * 1024


def _error(ename: str, evalue: str) -> dict[str, Any]:
    return {"output_type": "error", "ename": ename, "evalue": evalue, "traceback": []}


class _KernelDiedError(Exception):
    """The kernel exited or sent something other than a reply."""


class DesktopIPythonSandbox(BaseStatefulSandbox):
    """A sandboxed IPython interpreter whose state lasts until :meth:`restart`.

    Started on the first :meth:`execute_python`, and again after a restart or
    a crash. Its stderr goes to ``kernel.log`` in the session folder.

    Args:
        workspace_path: Where cells run and what they may write; ``None``
            uses a private session folder.
        timeout: Seconds a cell may run before it is interrupted.
        python_executable: The agent environment's interpreter, which needs
            ``ipython``. Defaults to the host's own.
        gpu_access: Give cells the GPU/NPU (Linux and macOS).
        allowed_domains: Domains cells may reach (see :class:`DesktopSandboxPolicy`).
        session_temp_dir: The session's temp folder (see :class:`DesktopSandboxPolicy`).
        operating_system: This machine's, e.g. the config's ``operating_system``.
    """

    def __init__(
        self,
        workspace_path: Path | None = None,
        *,
        timeout: float | None = None,
        python_executable: Path | None = None,
        gpu_access: bool = True,
        allowed_domains: Sequence[str] = (),
        session_temp_dir: Path | None = None,
        operating_system: OperatingSystem | None,
    ) -> None:
        self._policy = _new_policy(
            workspace_path,
            python_executable=python_executable,
            gpu_access=gpu_access,
            allowed_domains=allowed_domains,
            session_temp_dir=session_temp_dir,
            operating_system=operating_system,
        )
        self._timeout = timeout if timeout is not None else _DEFAULT_COMMAND_TIMEOUT
        self._kernel_path = self._policy.session_dir / "ipython_kernel.py"
        self._process: asyncio.subprocess.Process | None = None
        self._log: IO[bytes] | None = None
        self._lock = asyncio.Lock()
        self._ids = itertools.count(1)

    async def execute_python(self, code: str) -> StatefulExecResult:
        async with self._lock:
            process = await self._running_kernel()
            request_id = next(self._ids)
            try:
                await self._send(process, {"id": request_id, "code": code})
                return await asyncio.wait_for(self._reply(process, request_id), self._timeout)
            except TimeoutError:
                return await self._interrupt_after_timeout(process, request_id)
            except asyncio.CancelledError:
                # Its reply, when it comes, is skipped by the next call (see _reply).
                await self._send_interrupt(process)
                raise
            except _KernelDiedError as exc:
                await self._stop()
                return StatefulExecResult(
                    outputs=[
                        _error(
                            "KernelDied",
                            f"{exc} Its variables are lost; the next cell starts a new kernel.",
                        )
                    ]
                )

    async def interrupt(self) -> bool:
        # Not under the lock, which the running cell holds.
        process = self._process
        if not self._lock.locked() or process is None or process.returncode is not None:
            return False
        await self._send_interrupt(process)
        return True

    async def restart(self) -> None:
        async with self._lock:
            await self._stop()

    async def close(self) -> None:
        await self.restart()
        self._policy.remove()

    async def _running_kernel(self) -> asyncio.subprocess.Process:
        if self._process is not None and self._process.returncode is None:
            return self._process
        await self._stop()
        await self._policy.prepare()
        await asyncio.to_thread(shutil.copy2, _KERNEL_SCRIPT, self._kernel_path)
        python = shlex.quote(str(self._policy.python_executable))
        command = f"{python} -I -u {shlex.quote(str(self._kernel_path))}"
        log_path = self._policy.session_dir / "kernel.log"
        self._log = await asyncio.to_thread(open, log_path, "ab")  # closed in _stop
        self._process = await self._policy.spawn(
            await self._policy.wrap(command),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._log,
            env=self._policy.env(),
            cwd=str(self._policy.working_dir),
            limit=_REPLY_LIMIT_BYTES,
        )
        return self._process

    async def _interrupt_after_timeout(
        self, process: asyncio.subprocess.Process, request_id: int
    ) -> StatefulExecResult:
        await self._send_interrupt(process)
        try:
            result = await asyncio.wait_for(
                self._reply(process, request_id), _INTERRUPT_GRACE_SECONDS
            )
        except (TimeoutError, _KernelDiedError):
            await self._stop()
            return StatefulExecResult(
                outputs=[
                    _error(
                        "TimeoutError",
                        f"The cell ran past {self._timeout:g}s and could not be interrupted, so "
                        "the kernel was restarted: its variables are lost.",
                    )
                ]
            )
        result.outputs.append(
            _error(
                "TimeoutError",
                f"The cell ran past {self._timeout:g}s and was interrupted; variables are kept.",
            )
        )
        return result

    @staticmethod
    async def _send(process: asyncio.subprocess.Process, message: dict[str, Any]) -> None:
        assert process.stdin is not None
        try:
            process.stdin.write((json.dumps(message) + "\n").encode())
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise _KernelDiedError("The kernel stopped.") from exc

    async def _send_interrupt(self, process: asyncio.subprocess.Process) -> None:
        try:
            await self._send(process, {"interrupt": True})
        except _KernelDiedError:
            pass

    @staticmethod
    async def _reply(process: asyncio.subprocess.Process, request_id: int) -> StatefulExecResult:
        """The result of request *request_id*, skipping replies to earlier,
        cancelled ones."""
        assert process.stdout is not None
        while True:
            try:
                line = await process.stdout.readline()
            except ValueError as exc:  # a reply over _REPLY_LIMIT_BYTES
                raise _KernelDiedError("The cell's output was too large.") from exc
            if not line:
                raise _KernelDiedError("The kernel stopped.")
            try:
                reply = json.loads(line)
            except json.JSONDecodeError as exc:
                raise _KernelDiedError("The kernel sent an unreadable reply.") from exc
            if reply.get("id") == request_id:
                return StatefulExecResult(
                    execution_count=reply["execution_count"], outputs=reply["outputs"]
                )

    async def _stop(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            await terminate_process_tree(process)
        if self._log is not None:
            self._log.close()
            self._log = None
