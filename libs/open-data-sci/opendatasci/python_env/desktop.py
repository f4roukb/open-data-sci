"""A uv-managed virtual environment on the desktop."""

import asyncio
import importlib.metadata
import os
import re
import shutil
import sys
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import override

import uv
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from opendatasci._utils.fs_utils import opendatasci_home_dir
from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.python_env.base import NOT_SET_UP_MESSAGE, BasePythonEnv, PythonEnvSetupError
from opendatasci.python_env.requirements import (
    PREINSTALLED_PACKAGES,
    TRUSTED_PACKAGES,
    UntrustedRequirementError,
    lock_file,
    trusted_packages,
    untrusted_requirements,
)

__all__ = ["DesktopPythonEnv", "create_desktop_python_env"]

_READY_MARKER = ".opendatasci-ready"

# A line of uv's output on a package it adds: " + humanize==4.17.0".
_ADDED = re.compile(r"^ \+ (\S+?)==(\S+)", re.MULTILINE)

# The installer is the only part of OpenDataSci that runs third-party code
# outside the sandbox, so it gets a minimal host environment (no API keys or
# cloud credentials) plus whatever it needs to reach the package index.
_PASSTHROUGH = frozenset(
    {
        "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL",
        "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "no_proxy",
        # Windows
        "SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP",
    }
)  # fmt: skip


@dataclass(frozen=True)
class CommandResult:
    """Exit code and combined stdout/stderr of a finished command."""

    returncode: int
    output: str


LineCallback = Callable[[str], None]
CommandRunner = Callable[
    [Sequence[str], Mapping[str, str], LineCallback | None], Awaitable[CommandResult]
]


async def run_command(
    argv: Sequence[str], env: Mapping[str, str], on_line: LineCallback | None = None
) -> CommandResult:
    """Run *argv* with exactly *env*, capturing stdout and stderr together.

    Each line is passed to *on_line* as it is printed. Cancelling kills the command.
    """
    proc = await asyncio.create_subprocess_exec(
        *argv,
        env=dict(env),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    assert proc.stdout is not None
    lines: list[str] = []
    try:
        async for raw in proc.stdout:
            line = raw.decode(errors="replace").rstrip("\r\n")
            lines.append(line)
            if on_line is not None:
                on_line(line)
        await proc.wait()
    finally:
        if proc.returncode is None:
            proc.kill()
    return CommandResult(proc.returncode or 0, "".join(f"{line}\n" for line in lines))


def _installer_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key in _PASSTHROUGH or key.startswith("UV_")
    }


class DesktopPythonEnv(BasePythonEnv):
    """A virtual environment at *root*, created and extended with ``uv``.

    Args:
        root: Directory of the virtual environment. Keep it outside any
            workspace the sandbox can write to, so sandboxed code can't alter
            the installed packages.
        uv_bin: Path to the ``uv`` executable.
        requirements_file: The pinned packages installed when the environment is created.
        trusted: Names of the packages :meth:`install` accepts without the user's approval.
        python: Interpreter the environment is created from.
        operating_system: This machine's, which decides the environment's layout.
        run: Executes the ``uv`` commands; injectable for testing.
    """

    def __init__(
        self,
        root: Path,
        *,
        uv_bin: Path,
        requirements_file: Path,
        trusted: frozenset[str] = TRUSTED_PACKAGES,
        python: str | None = None,
        operating_system: OperatingSystem | None,
        run: CommandRunner = run_command,
    ) -> None:
        self._root = root
        self._uv = str(uv_bin)
        self._requirements_file = requirements_file
        self._trusted = trusted
        self._python = python or sys.executable
        self._run = run
        self._on_windows = operating_system is OperatingSystem.WINDOWS
        # Installs mutate shared state, so they run one at a time.
        self._lock = asyncio.Lock()

    @property
    @override
    def python_executable(self) -> Path:
        if self._on_windows:
            return self._root / "Scripts" / "python.exe"
        return self._root / "bin" / "python"

    @override
    async def installed_packages(self) -> frozenset[str]:
        return frozenset(await asyncio.to_thread(self._installed_versions))

    def _installed_versions(self) -> dict[str, str]:
        pattern = "Lib/site-packages" if self._on_windows else "lib/python*/site-packages"
        site_packages = [str(path) for path in self._root.glob(pattern)]
        return {
            canonicalize_name(dist.metadata["Name"]): dist.version
            for dist in importlib.metadata.distributions(path=site_packages)
            if dist.metadata["Name"]
        }

    def _pins(self, requirements: Sequence[str]) -> list[str]:
        """The preinstalled packages at their installed versions, but for those
        among *requirements*. Every workspace's code relies on them, and an
        installation would replace them to suit the new package."""
        requested = {canonicalize_name(Requirement(spec).name) for spec in requirements}
        installed = self._installed_versions()
        return [
            f"{name}=={installed[name]}"
            for name in sorted(PREINSTALLED_PACKAGES - requested)
            if name in installed
        ]

    @override
    async def is_ready(self) -> bool:
        return await asyncio.to_thread((self._root / _READY_MARKER).exists)

    @override
    async def ensure(self, on_output: LineCallback | None = None) -> None:
        async with self._lock:
            if await self.is_ready():
                return
            # Anything here without the marker is a half-built leftover.
            await asyncio.to_thread(shutil.rmtree, self._root, ignore_errors=True)
            await self._checked(
                [self._uv, "venv", "--python", self._python, str(self._root)],
                "create environment",
                on_output,
            )
            await self._pip_install(["-r", str(self._requirements_file)], on_output)
            await asyncio.to_thread((self._root / _READY_MARKER).touch)

    @override
    def untrusted_requirements(self, requirements: Sequence[str]) -> list[str]:
        return untrusted_requirements(requirements, self._trusted)

    @override
    async def install(self, requirements: Sequence[str], *, approved: Collection[str] = ()) -> str:
        untrusted = self.untrusted_requirements(requirements)
        if refused := [spec for spec in untrusted if spec not in approved]:
            raise UntrustedRequirementError(f"Not approved by the user: {', '.join(refused)}.")
        return await self._install_beside_preinstalled(requirements)

    @override
    async def resolve(self, requirements: Sequence[str]) -> dict[str, str]:
        self.untrusted_requirements(requirements)  # refuses what isn't a plain requirement
        output = await self._install_beside_preinstalled(requirements, "--dry-run")
        return {canonicalize_name(name): version for name, version in _ADDED.findall(output)}

    async def _install_beside_preinstalled(self, requirements: Sequence[str], *options: str) -> str:
        async with self._lock:
            if not await self.is_ready():
                raise PythonEnvSetupError(NOT_SET_UP_MESSAGE)
            pins = await asyncio.to_thread(self._pins, requirements)
            return await self._pip_install([*options, *requirements, *pins])

    async def _pip_install(
        self, requirements: Sequence[str], on_output: LineCallback | None = None
    ) -> str:
        # Wheels only: building a source distribution would run arbitrary build scripts.
        return await self._checked(
            [
                self._uv, "pip", "install",
                "--python", str(self.python_executable),
                "--only-binary", ":all:",
                *requirements,
            ],
            "install packages",
            on_output,
        )  # fmt: skip

    async def _checked(
        self, argv: Sequence[str], action: str, on_output: LineCallback | None = None
    ) -> str:
        result = await self._run(argv, _installer_env(), on_output)
        if result.returncode != 0:
            raise PythonEnvSetupError(f"Failed to {action}:\n{result.output.strip()}")
        return result.output.strip()


def create_desktop_python_env(
    *,
    deep_learning: bool,
    root: Path | None = None,
    operating_system: OperatingSystem | None,
) -> DesktopPythonEnv:
    """The user's default environment, shared by every workspace on this machine.

    Args:
        deep_learning: Include the deep-learning frameworks among the base packages.
        root: Where to create it. Defaults to ``~/.opendatasci/pyenvs/default``,
            outside every workspace, so sandboxed code can read but not alter it.
        operating_system: This machine's, e.g. the config's ``operating_system``.
    """
    return DesktopPythonEnv(
        root or opendatasci_home_dir() / "pyenvs" / "default",
        uv_bin=Path(uv.find_uv_bin()),
        requirements_file=lock_file(deep_learning=deep_learning),
        trusted=trusted_packages(deep_learning=deep_learning),
        operating_system=operating_system,
    )
