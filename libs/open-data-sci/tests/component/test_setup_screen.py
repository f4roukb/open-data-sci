"""Component tests for SetupScreen, driven through Textual's pilot.

It runs the setup the user confirmed at the end of the wizard: the sandbox's
system packages, the clipboard tool, then the Python environment. The sandbox
and the environment are required, so a problem with them offers to try again,
go back to the wizard or quit, never to skip; the clipboard tool may be skipped.
"""

import asyncio
import contextlib
import subprocess
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import pytest
from textual.widgets import ProgressBar

import opendatasci._tui.screens.setup_screen as setup_screen_module
from opendatasci._tui.screens.setup_screen import SetupScreen
from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.sandbox.desktop import SystemDependencyStatus
from tests.component.test_startup_wizard_screen import Host, option_ids, static_text

_ARGV = ["sudo", "apt-get", "install", "-y", "socat"]
_CLIPBOARD_ARGV = ["sudo", "apt-get", "install", "-y", "wl-clipboard"]


class FakePythonEnv(BasePythonEnv):
    """Prints its scripted lines, optionally waits for a release, then succeeds or fails."""

    def __init__(
        self, lines: Sequence[str] = (), *, fail: bool = False, gate: asyncio.Event | None = None
    ) -> None:
        self.lines, self.fail, self.gate = lines, fail, gate
        self.attempts = 0

    @property
    def python_executable(self) -> Path:
        return Path("/envs/default/bin/python")

    async def is_ready(self) -> bool:
        return False

    async def installed_packages(self) -> frozenset[str]:
        return frozenset()

    async def ensure(self, on_output: Callable[[str], None] | None = None) -> None:
        self.attempts += 1
        for line in self.lines:
            if on_output:
                on_output(line)
        if self.gate is not None:
            await self.gate.wait()
        if self.fail:
            raise PythonEnvSetupError("Failed to install packages:\nno network")

    def untrusted_requirements(self, requirements: Sequence[str]) -> list[str]:
        return []

    async def resolve(self, requirements: Sequence[str]) -> dict[str, str]:
        return {}

    async def install(self, requirements: Sequence[str], *, approved: Collection[str] = ()) -> str:
        return ""


class SuspendingHost(Host):
    def suspend(self) -> contextlib.AbstractContextManager[None]:  # type: ignore[override]
        return contextlib.nullcontext()  # the real app hands the terminal to sudo


class System:
    """The host's packages and package managers, as the screen sees them."""

    def __init__(
        self, *, installed: bool = False, busy: bool = False, clipboard_installed: bool = True
    ) -> None:
        self.installed = installed
        self.clipboard_installed = clipboard_installed
        self.busy = [(360012, "unattended-upgr")] if busy else []
        self.argv: list[str] | None = _ARGV
        self.clipboard_argv: list[str] | None = _CLIPBOARD_ARGV
        self.fail_install = False
        self.installs: list[list[str]] = []

    def status(self, operating_system: OperatingSystem) -> SystemDependencyStatus:
        return SystemDependencyStatus(
            satisfied=self.installed,
            platform="linux",
            supported=True,
            description="socat",
            manual_install_hint="sudo apt-get install -y socat",
        )

    def missing_clipboard_package(self, operating_system: OperatingSystem) -> str | None:
        return None if self.clipboard_installed else "wl-clipboard"

    def clipboard_install_command(self, packages: list[str]) -> list[str] | None:
        assert packages == ["wl-clipboard"]
        return self.clipboard_argv

    def run(self, argv: list[str], check: bool) -> None:
        self.installs.append(argv)
        if self.fail_install:
            raise subprocess.CalledProcessError(100, argv)
        if argv == _CLIPBOARD_ARGV:
            self.clipboard_installed = True
        else:
            self.installed = True

    @contextlib.contextmanager
    def patched(self) -> Iterator[None]:
        with (
            patch.object(setup_screen_module, "get_system_dependency_status", self.status),
            patch.object(setup_screen_module, "build_auto_install_command", lambda _: self.argv),
            patch.object(setup_screen_module, "running_package_managers", lambda: self.busy),
            patch.object(setup_screen_module.subprocess, "run", self.run),
            patch.object(
                setup_screen_module.system_clipboard,
                "missing_package",
                self.missing_clipboard_package,
            ),
            patch.object(
                setup_screen_module, "build_linux_install_command", self.clipboard_install_command
            ),
        ):
            yield


class Harness:
    def __init__(
        self,
        system: System,
        python_env: FakePythonEnv | None = None,
        *,
        clipboard_package: str | None = None,
        install_system_packages: bool = True,
    ) -> None:
        self.system = system
        self.python_env = python_env
        self.done = 0
        self.back = 0
        self.screen = SetupScreen(
            install_system_packages=install_system_packages,
            clipboard_package=clipboard_package,
            operating_system=OperatingSystem.LINUX,
            python_env=python_env,
            on_done=self._done,
            on_back=self._back,
        )
        self.app = SuspendingHost(self.screen)

    def _done(self) -> None:
        self.done += 1

    def _back(self) -> None:
        self.back += 1

    def text(self) -> str:
        return static_text(self.screen, "#setup-body Static")

    @contextlib.asynccontextmanager
    async def running(self):
        with self.system.patched():
            async with self.app.run_test() as pilot:
                await self.settle(pilot)
                yield pilot

    async def settle(self, pilot) -> None:
        await pilot.pause()
        await self.app.workers.wait_for_complete()
        await pilot.pause()


async def test_installs_the_packages_then_builds_the_environment() -> None:
    harness = Harness(System(), FakePythonEnv())
    async with harness.running():
        assert harness.system.installs == [_ARGV]
        assert harness.python_env is not None and harness.python_env.attempts == 1
        assert harness.done == 1


async def test_packages_installed_meanwhile_are_not_installed_again() -> None:
    harness = Harness(System(installed=True))
    async with harness.running():
        assert harness.system.installs == []
        assert harness.done == 1


async def test_a_busy_package_manager_is_shown_before_installing() -> None:
    harness = Harness(System(busy=True))
    async with harness.running() as pilot:
        assert "automatic updates" in harness.text()
        assert "360012" not in harness.text()  # a process id means nothing to the user
        assert option_ids(harness.screen) == ["install", "quit"]
        assert harness.system.installs == []

        await pilot.press("enter")  # install now: the package manager waits for its turn
        await harness.settle(pilot)

        assert harness.system.installs == [_ARGV]
        assert harness.done == 1


async def test_a_busy_package_manager_can_be_left_for_later() -> None:
    harness = Harness(System(busy=True))
    async with harness.running() as pilot:
        await pilot.press("down", "enter")
        await harness.settle(pilot)

        assert harness.app.exits == 1
        assert harness.system.installs == []
        assert harness.done == 0


async def test_without_a_package_manager_it_shows_the_command_and_checks_again() -> None:
    system = System()
    system.argv = None
    harness = Harness(system)
    async with harness.running() as pilot:
        assert "sudo apt-get install -y socat" in harness.text()
        assert option_ids(harness.screen) == ["check", "quit"]

        await pilot.press("enter")
        await harness.settle(pilot)
        assert harness.done == 0  # still missing

        system.installed = True  # the user ran the command in another terminal
        await pilot.press("enter")
        await harness.settle(pilot)
        assert harness.done == 1


async def test_a_failed_install_can_be_retried_but_not_skipped() -> None:
    system = System()
    system.fail_install = True
    harness = Harness(system)
    async with harness.running() as pilot:
        assert option_ids(harness.screen) == ["retry", "quit"]

        system.fail_install = False
        await pilot.press("enter")
        await harness.settle(pilot)

        assert len(system.installs) == 2
        assert harness.done == 1


async def test_a_failed_environment_build_can_be_retried_but_not_skipped() -> None:
    python_env = FakePythonEnv(fail=True)
    harness = Harness(System(installed=True), python_env)
    async with harness.running() as pilot:
        assert "no network" in harness.text()
        assert option_ids(harness.screen) == ["retry", "quit"]

        python_env.fail = False
        await pilot.press("enter")
        await harness.settle(pilot)

        assert python_env.attempts == 2
        assert harness.done == 1


async def test_shows_progress_and_the_latest_installer_line_while_building() -> None:
    gate = asyncio.Event()
    harness = Harness(
        System(installed=True),
        FakePythonEnv(["Resolved 40 packages", "Downloading numpy"], gate=gate),
    )
    with harness.system.patched():
        async with harness.app.run_test() as pilot:
            await pilot.pause()

            assert harness.screen.query_one(ProgressBar).total is None
            assert "Downloading numpy" in static_text(harness.screen, "#setup-latest-line")
            assert harness.done == 0

            gate.set()
            await harness.settle(pilot)
            assert harness.done == 1


@pytest.mark.parametrize(
    ("key", "back", "exits"), [("shift+tab", 1, 0), ("escape", 1, 0), ("ctrl+d", 0, 1)]
)
async def test_can_go_back_or_quit_at_any_point(key: str, back: int, exits: int) -> None:
    gate = asyncio.Event()
    harness = Harness(System(installed=True), FakePythonEnv(gate=gate))  # building
    with harness.system.patched():
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press(key)
            await pilot.pause()

            assert (harness.back, harness.app.exits) == (back, exits)
            assert harness.done == 0
            if back:  # the build was cancelled with the screen
                gate.set()
                await harness.settle(pilot)
                assert harness.done == 0

    harness = Harness(System(busy=True))  # at a prompt
    async with harness.running() as pilot:
        await pilot.press(key)
        assert (harness.back, harness.app.exits) == (back, exits)


class TestClipboardTool:
    async def test_installed_after_the_sandbox_packages_and_before_the_environment(self) -> None:
        python_env = FakePythonEnv()
        harness = Harness(
            System(clipboard_installed=False), python_env, clipboard_package="wl-clipboard"
        )
        async with harness.running():
            assert harness.system.installs == [_ARGV, _CLIPBOARD_ARGV]
            assert python_env.attempts == 1
            assert harness.done == 1

    async def test_installed_meanwhile_it_is_not_installed_again(self) -> None:
        harness = Harness(System(installed=True), clipboard_package="wl-clipboard")
        async with harness.running():
            assert harness.system.installs == []
            assert harness.done == 1

    async def test_a_failed_install_can_be_skipped(self) -> None:
        system = System(installed=True, clipboard_installed=False)
        system.fail_install = True
        harness = Harness(system, clipboard_package="wl-clipboard")
        async with harness.running() as pilot:
            assert option_ids(harness.screen) == ["retry", "skip", "quit"]

            await pilot.press("down", "enter")
            await harness.settle(pilot)

            assert harness.done == 1
            assert len(system.installs) == 1

    async def test_without_a_package_manager_it_names_the_package(self) -> None:
        system = System(installed=True, clipboard_installed=False)
        system.clipboard_argv = None
        harness = Harness(system, clipboard_package="wl-clipboard")
        async with harness.running() as pilot:
            assert "wl-clipboard" in harness.text()
            assert "copy and paste" in harness.text().lower()
            assert option_ids(harness.screen) == ["check", "skip", "quit"]

            system.clipboard_installed = True  # the user installed it in another terminal
            await pilot.press("enter")
            await harness.settle(pilot)
            assert harness.done == 1

    async def test_alone_it_is_installed_without_the_sandbox_packages(self) -> None:
        harness = Harness(
            System(clipboard_installed=False),
            clipboard_package="wl-clipboard",
            install_system_packages=False,
        )
        async with harness.running():
            assert harness.system.installs == [_CLIPBOARD_ARGV]
            assert harness.done == 1
