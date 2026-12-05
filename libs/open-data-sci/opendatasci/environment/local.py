"""A uv-managed virtual environment on the local machine."""

import asyncio
import os
import shutil
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import override

import uv

from opendatasci.environment.base import BaseEnvironment, EnvironmentSetupError
from opendatasci.environment.requirements import (
    TRUSTED_PACKAGES,
    default_base_requirements,
    trusted_packages,
    validate_requirements,
)

_READY_MARKER = ".opendatasci-ready"

# The installer is the only part of OpenDataSci that runs third-party code
# outside the sandbox, so it gets a minimal host environment (no API keys or
# cloud credentials) plus whatever it needs to reach the package index.
_PASSTHROUGH = frozenset(
    {
        "PATH", "HOME", "TMPDIR", "LANG", "LC_ALL",
        "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE",
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "no_proxy",
    }
)  # fmt: skip


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    output: str


CommandRunner = Callable[[Sequence[str], Mapping[str, str]], Awaitable[CommandResult]]


async def run_command(argv: Sequence[str], env: Mapping[str, str]) -> CommandResult:
    """Run *argv* with exactly *env*, capturing stdout and stderr together."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        env=dict(env),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    stdout, _ = await proc.communicate()
    return CommandResult(proc.returncode or 0, stdout.decode(errors="replace"))


def _installer_env() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key in _PASSTHROUGH or key.startswith("UV_")
    }


class LocalEnvironment(BaseEnvironment):
    """A virtual environment at *root*, created and extended with ``uv``.

    Args:
        root: Directory of the virtual environment. Keep it outside any
            workspace the sandbox can write to, so sandboxed code can't alter
            the installed packages.
        uv_bin: Path to the ``uv`` executable.
        base_requirements: Packages installed when the environment is created.
        trusted: Names of the packages :meth:`install` accepts.
        python: Interpreter the environment is created from.
        run: Executes the ``uv`` commands; injectable for testing.
    """

    def __init__(
        self,
        root: Path,
        *,
        uv_bin: Path,
        base_requirements: Sequence[str],
        trusted: frozenset[str] = TRUSTED_PACKAGES,
        python: str | None = None,
        run: CommandRunner = run_command,
    ) -> None:
        self._root = root
        self._uv = str(uv_bin)
        self._base_requirements = list(base_requirements)
        self._trusted = trusted
        self._python = python or sys.executable
        self._run = run
        # Installs mutate shared state, so they run one at a time.
        self._lock = asyncio.Lock()

    @property
    @override
    def python_executable(self) -> Path:
        return self._root / "bin" / "python"

    @override
    async def ensure(self) -> None:
        async with self._lock:
            await self._ensure_locked()

    @override
    async def install(self, requirements: Sequence[str]) -> str:
        requirements = validate_requirements(requirements, self._trusted)
        async with self._lock:
            await self._ensure_locked()
            return await self._pip_install(requirements)

    async def _ensure_locked(self) -> None:
        if (self._root / _READY_MARKER).exists():
            return
        # Anything here without the marker is a half-built leftover.
        shutil.rmtree(self._root, ignore_errors=True)
        await self._checked(
            [self._uv, "venv", "--python", self._python, str(self._root)], "create environment"
        )
        await self._pip_install(self._base_requirements)
        (self._root / _READY_MARKER).touch()

    async def _pip_install(self, requirements: Sequence[str]) -> str:
        # Wheels only: building a source distribution would run arbitrary build scripts.
        return await self._checked(
            [
                self._uv, "pip", "install",
                "--python", str(self.python_executable),
                "--only-binary", ":all:",
                *requirements,
            ],
            "install packages",
        )  # fmt: skip

    async def _checked(self, argv: Sequence[str], action: str) -> str:
        result = await self._run(argv, _installer_env())
        if result.returncode != 0:
            raise EnvironmentSetupError(f"Failed to {action}:\n{result.output.strip()}")
        return result.output.strip()


def create_local_environment(*, deep_learning: bool, root: Path | None = None) -> LocalEnvironment:
    """The user's default environment, shared by every workspace on this machine.

    Args:
        deep_learning: Include the deep-learning frameworks among the base packages.
        root: Where to create it. Defaults to ``~/.opendatasci/envs/default``,
            outside every workspace, so sandboxed code can read but not alter it.
    """
    return LocalEnvironment(
        root or Path.home() / ".opendatasci" / "envs" / "default",
        uv_bin=Path(uv.find_uv_bin()),
        base_requirements=default_base_requirements(deep_learning=deep_learning),
        trusted=trusted_packages(deep_learning=deep_learning),
    )
