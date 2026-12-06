"""Unit tests for BaseSandbox.list_packages, built on the sandbox's own execute()."""

import pytest

from opendatasci.sandbox.base import BaseSandbox, SandboxExecResult


class _Sandbox(BaseSandbox):
    def __init__(self, result: SandboxExecResult) -> None:
        self._result = result
        self.executed: list[str] = []

    async def execute(self, code, on_stdout_line=None):  # type: ignore[no-untyped-def]
        self.executed.append(code)
        return self._result

    async def execute_cli(self, command: str) -> SandboxExecResult:
        raise NotImplementedError


async def test_returns_one_entry_per_line_of_output() -> None:
    sandbox = _Sandbox(SandboxExecResult(success=True, stdout="numpy==2.5.5\npandas==3.1.2\n"))

    assert await sandbox.list_packages() == ["numpy==2.5.5", "pandas==3.1.2"]


async def test_asks_the_sandbox_to_report_its_installed_distributions() -> None:
    sandbox = _Sandbox(SandboxExecResult(success=True, stdout=""))
    await sandbox.list_packages()

    assert "importlib.metadata" in sandbox.executed[0]


async def test_the_listing_code_runs_and_prints_name_and_version(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sandbox = _Sandbox(SandboxExecResult(success=True, stdout=""))
    await sandbox.list_packages()

    exec(sandbox.executed[0], {})  # noqa: S102 - the snippet is our own constant

    assert "pytest==" in capsys.readouterr().out


async def test_failure_raises_with_the_sandbox_error() -> None:
    sandbox = _Sandbox(SandboxExecResult(success=False, error="session expired"))

    with pytest.raises(RuntimeError, match="session expired"):
        await sandbox.list_packages()
