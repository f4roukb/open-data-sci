"""Component tests: running code on Windows, where it isn't sandboxed.

On Windows they use the real Git Bash. Elsewhere, the host's own bash stands in
for it, which checks everything but Windows' processes.
"""

import asyncio
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest

from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.sandbox import desktop
from opendatasci.sandbox.desktop import (
    DesktopIPythonSandbox,
    DesktopSandbox,
    WindowsUnsandboxedPolicy,
    find_git_bash,
    get_system_dependency_status,
)


@pytest.fixture(autouse=True)
def _windows() -> Iterator[None]:
    if sys.platform == "win32":
        yield
        return
    bash = shutil.which("bash")
    assert bash is not None
    with patch.object(desktop, "find_git_bash", return_value=Path(bash)):
        yield


@pytest.fixture
def sandbox(tmp_path: Path) -> DesktopSandbox:
    return DesktopSandbox(workspace_path=tmp_path, operating_system=OperatingSystem.WINDOWS)


async def test_commands_run_in_the_workspace(sandbox: DesktopSandbox, tmp_path: Path) -> None:
    result = await sandbox.execute_command('echo "it\'s" \'a "test"\' > out.txt && cat out.txt')
    assert result.success, result
    assert result.stdout == 'it\'s a "test"'
    assert (tmp_path / "out.txt").exists()


async def test_python3_is_the_environments_python(sandbox: DesktopSandbox) -> None:
    result = await sandbox.execute_command("python3 -c 'import sys\nprint(sys.executable, \"é\")'")
    executable, accented = result.stdout.rsplit(" ", 1)
    assert Path(executable) == Path(sys.executable)
    assert accented == "é"


async def test_a_failing_command_reports_its_exit_code(sandbox: DesktopSandbox) -> None:
    result = await sandbox.execute_command("exit 3")
    assert result.error == "Command failed (exit 3)"


async def test_python_code_runs(sandbox: DesktopSandbox) -> None:
    result = await sandbox.execute_python("print('hi'); result = 41 + 1")
    assert (result.success, result.stdout.strip(), result.output) == (True, "hi", "42")


async def test_api_keys_stay_out_of_commands(
    sandbox: DesktopSandbox, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    assert "secret" not in (await sandbox.execute_command("env")).stdout


async def test_a_command_past_its_timeout_is_stopped_with_its_children(tmp_path: Path) -> None:
    sandbox = DesktopSandbox(
        workspace_path=tmp_path, operating_system=OperatingSystem.WINDOWS, command_timeout=2
    )
    late = "import time, pathlib; time.sleep(4); pathlib.Path('late').touch()"
    result = await sandbox.execute_command(f'python3 -c "{late}"; true')
    assert "timed out" in (result.error or "")
    await asyncio.sleep(3)
    assert not (tmp_path / "late").exists()


async def test_there_is_no_network_control(sandbox: DesktopSandbox) -> None:
    assert isinstance(sandbox._policy, WindowsUnsandboxedPolicy)
    assert not sandbox.controls_network
    assert sandbox.disallowed_domains(["example.com"]) == []


async def test_notebook_cells_keep_state_and_can_be_interrupted(tmp_path: Path) -> None:
    kernel = DesktopIPythonSandbox(
        workspace_path=tmp_path, operating_system=OperatingSystem.WINDOWS, timeout=60
    )
    try:
        await kernel.execute_python("import numpy, time; x = 41")
        running = asyncio.create_task(kernel.execute_python("time.sleep(50)"))
        await asyncio.sleep(1)
        assert await kernel.interrupt()
        result = await asyncio.wait_for(running, 10)
        assert result.outputs[-1]["ename"] == "KeyboardInterrupt"
        [output] = (await kernel.execute_python("x + 1")).outputs
        assert output["data"]["text/plain"] == "42"
    finally:
        await kernel.close()


def test_git_bash_is_the_only_dependency() -> None:
    assert get_system_dependency_status(OperatingSystem.WINDOWS).satisfied
    with patch.object(desktop, "find_git_bash", return_value=None):
        status = get_system_dependency_status(OperatingSystem.WINDOWS)
    assert (status.satisfied, status.supported) == (False, True)
    assert "Git.Git" in (status.manual_install_hint or "")


def test_git_bash_is_found_from_git_on_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    bash = tmp_path / "Git" / "bin" / "bash.exe"
    bash.parent.mkdir(parents=True)
    bash.touch()
    with patch.object(shutil, "which", return_value=str(tmp_path / "Git" / "cmd" / "git.exe")):
        # The function itself, not the fixture's stand-in.
        assert find_git_bash() == bash
