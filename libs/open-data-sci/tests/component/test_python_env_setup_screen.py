"""Component tests for PythonEnvSetupScreen, driven through Textual's pilot."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Sequence

import pytest
from textual.app import App
from textual.widgets import OptionList, ProgressBar, Static

from opendatasci._tui.screens.python_env_setup_screen import PythonEnvSetupScreen
from opendatasci._tui.style import theme
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError


class _FakePythonEnv(BasePythonEnv):
    """Prints its scripted lines, optionally waits for a release, then succeeds or fails."""

    def __init__(
        self, lines: Sequence[str] = (), *, fail: bool = False, gate: asyncio.Event | None = None
    ) -> None:
        self.lines, self.fail, self.gate = lines, fail, gate
        self.attempts = 0

    @property
    def python_executable(self) -> Path:
        return Path("/envs/default/bin/python")

    def is_ready(self) -> bool:
        return False

    def installed_packages(self) -> frozenset[str]:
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


class _Host(App[None]):
    def __init__(self, screen: PythonEnvSetupScreen) -> None:
        super().__init__()
        self._screen = screen

    def get_css_variables(self) -> dict[str, str]:
        # The real app exposes the active theme as $ods-* variables; mirror that.
        variables = super().get_css_variables()
        variables.update({f"ods-{key.replace('_', '-')}": v for key, v in theme.active.items()})
        return variables

    def on_mount(self) -> None:
        self.push_screen(self._screen)


class _Harness:
    def __init__(self, python_env: _FakePythonEnv, deep_learning: bool | None) -> None:
        self.python_env = python_env
        self.requested: list[bool] = []
        self.completed: list[bool] = []
        self.screen = PythonEnvSetupScreen(
            self._create, deep_learning=deep_learning, on_complete=self.completed.append
        )
        self.app = _Host(self.screen)

    def _create(self, deep_learning: bool) -> BasePythonEnv:
        self.requested.append(deep_learning)
        return self.python_env

    def text(self, selector: str) -> str:
        return str(self.screen.query_one(selector, Static).render())


async def _settle(harness: _Harness) -> None:
    await harness.app.workers.wait_for_complete()


async def test_asks_about_deep_learning_when_the_choice_is_unset() -> None:
    harness = _Harness(_FakePythonEnv(), deep_learning=None)
    async with harness.app.run_test() as pilot:
        await pilot.pause()

        options = harness.screen.query_one(OptionList)

        assert options.option_count == 2
        assert harness.requested == []  # nothing is built before the user answers


async def test_standard_choice_builds_without_deep_learning() -> None:
    harness = _Harness(_FakePythonEnv(), deep_learning=None)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter")
        await _settle(harness)
        await pilot.pause()

        assert harness.requested == [False]
        assert harness.completed == [False]


async def test_deep_learning_choice_builds_with_deep_learning() -> None:
    harness = _Harness(_FakePythonEnv(), deep_learning=None)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")
        await _settle(harness)
        await pilot.pause()

        assert harness.requested == [True]
        assert harness.completed == [True]


@pytest.mark.parametrize("configured", [True, False])
async def test_does_not_ask_when_the_choice_is_already_made(configured: bool) -> None:
    harness = _Harness(_FakePythonEnv(), deep_learning=configured)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await _settle(harness)
        await pilot.pause()

        assert harness.requested == [configured]
        assert harness.completed == [configured]


async def test_shows_a_progress_bar_and_the_latest_installer_line_while_building() -> None:
    gate = asyncio.Event()
    harness = _Harness(
        _FakePythonEnv(["Resolved 40 packages", "Downloading numpy"], gate=gate),
        deep_learning=False,
    )
    async with harness.app.run_test() as pilot:
        await pilot.pause()

        assert harness.screen.query_one(ProgressBar).total is None  # indeterminate
        assert "Downloading numpy" in harness.text("#env-latest-line")
        assert harness.completed == []

        gate.set()
        await _settle(harness)
        await pilot.pause()

        assert harness.completed == [False]


async def test_a_failed_build_can_be_retried() -> None:
    python_env = _FakePythonEnv(fail=True)
    harness = _Harness(python_env, deep_learning=False)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await _settle(harness)
        await pilot.pause()

        assert "no network" in harness.text("#env-error")
        assert harness.completed == []

        python_env.fail = False
        await pilot.press("enter")  # "Try again" is first
        await _settle(harness)
        await pilot.pause()

        assert python_env.attempts == 2
        assert harness.completed == [False]


async def test_a_failed_build_can_be_skipped_without_blocking_startup() -> None:
    harness = _Harness(_FakePythonEnv(fail=True), deep_learning=True)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await _settle(harness)
        await pilot.pause()

        await pilot.press("down", "enter")  # "Continue anyway"

        assert harness.completed == [True]
