"""Component tests for SetupScreen, driven through Textual's pilot.

It runs the setup the user confirmed at the end of the wizard: the system
packages, then the Python environment. Both are required, so a problem offers
to try again, go back to the wizard or quit, never to skip.
"""

import asyncio
import contextlib
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import pytest
from textual.widgets import ProgressBar

import opendatasci._tui.screens.setup_screen as setup_screen_module
from opendatasci._tui.screens.setup_screen import SetupScreen
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.sandbox.desktop import SystemDependencyStatus
from tests.component.test_startup_wizard_screen import Host, option_ids, static_text

_ARGV = ["sudo", "apt-get", "install", "-y", "socat"]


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

    async def install(self, requirements: Sequence[str]) -> str:
        return ""


class SuspendingHost(Host):
    def suspend(self) -> contextlib.AbstractContextManager[None]:  # type: ignore[override]
        return contextlib.nullcontext()  # the real app hands the terminal to sudo


class System:
    """The host's packages and package managers, as the screen sees them."""

    def __init__(self, *, installed: bool = False, busy: bool = False) -> None:
        self.installed = installed
        self.busy = [(360012, "unattended-upgr")] if busy else []
        self.argv: list[str] | None = _ARGV
        self.fail_install = False
        self.installs: list[list[str]] = []

    def status(self) -> SystemDependencyStatus:
        return SystemDependencyStatus(
            satisfied=self.installed,
            platform="linux",
            supported=True,
            description="socat",
            manual_install_hint="sudo apt-get install -y socat",
        )

    def run(self, argv: list[str], check: bool) -> None:
        self.installs.append(argv)
        if self.fail_install:
            raise subprocess.CalledProcessError(100, argv)
        self.installed = True

    @contextlib.contextmanager
    def patched(self) -> Iterator[None]:
        with (
            patch.object(setup_screen_module, "get_system_dependency_status", self.status),
            patch.object(setup_screen_module, "build_auto_install_command", lambda _: self.argv),
            patch.object(setup_screen_module, "running_package_managers", lambda: self.busy),
            patch.object(setup_screen_module.subprocess, "run", self.run),
        ):
            yield


class Harness:
    def __init__(self, system: System, python_env: FakePythonEnv | None = None) -> None:
        self.system = system
        self.python_env = python_env
        self.done = 0
        self.back = 0
        self.screen = SetupScreen(
            install_system_packages=True,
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
        assert "unattended-upgr" in harness.text()
        assert "360012" in harness.text()
        assert option_ids(harness.screen) == ["install", "back", "quit"]
        assert harness.system.installs == []

        await pilot.press("enter")  # install now: the package manager waits for its turn
        await harness.settle(pilot)

        assert harness.system.installs == [_ARGV]
        assert harness.done == 1


@pytest.mark.parametrize(("press", "back", "exits"), [(["down"], 1, 0), (["down", "down"], 0, 1)])
async def test_a_busy_package_manager_can_be_left_for_later(
    press: list[str], back: int, exits: int
) -> None:
    harness = Harness(System(busy=True))
    async with harness.running() as pilot:
        await pilot.press(*press, "enter")
        await harness.settle(pilot)

        assert (harness.back, harness.app.exits) == (back, exits)
        assert harness.system.installs == []
        assert harness.done == 0


async def test_without_a_package_manager_it_shows_the_command_and_checks_again() -> None:
    system = System()
    system.argv = None
    harness = Harness(system)
    async with harness.running() as pilot:
        assert "sudo apt-get install -y socat" in harness.text()
        assert option_ids(harness.screen) == ["check", "back", "quit"]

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
        assert option_ids(harness.screen) == ["retry", "back", "quit"]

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
        assert option_ids(harness.screen) == ["retry", "back", "quit"]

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


async def test_escape_quits_at_any_point() -> None:
    gate = asyncio.Event()
    harness = Harness(System(installed=True), FakePythonEnv(gate=gate))  # building
    with harness.system.patched():
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("escape")

            assert harness.app.exits == 1
            assert harness.done == 0
            gate.set()

    harness = Harness(System(busy=True))  # at a prompt
    async with harness.running() as pilot:
        await pilot.press("escape")
        assert harness.app.exits == 1
