"""Unit tests for opendatasci.sandbox.base."""

import pytest

from opendatasci.sandbox.base import (
    BaseStatelessSandbox,
    SandboxExecResult,
    runner_env,
)


class TestSandboxExecResultDefaults:
    def test_required_field_success(self) -> None:
        r = SandboxExecResult(success=True)
        assert r.success is True

    def test_output_defaults_to_none(self) -> None:
        assert SandboxExecResult(success=True).output is None

    def test_stdout_defaults_to_empty_string(self) -> None:
        assert SandboxExecResult(success=True).stdout == ""

    def test_error_defaults_to_none(self) -> None:
        assert SandboxExecResult(success=True).error is None

    def test_code_defaults_to_empty_string(self) -> None:
        assert SandboxExecResult(success=True).code == ""


class TestFromCli:
    def test_success_combines_stdout_and_stderr(self) -> None:
        r = SandboxExecResult.from_cli("ls", stdout="a", stderr="warn", exit_code=0)
        assert r == SandboxExecResult(success=True, stdout="a\nwarn", code="ls")

    def test_skips_empty_streams(self) -> None:
        assert SandboxExecResult.from_cli("ls", stdout="", stderr="e", exit_code=0).stdout == "e"

    def test_nonzero_exit_fails(self) -> None:
        r = SandboxExecResult.from_cli("ls", stdout="", stderr="no", exit_code=2)
        assert r == SandboxExecResult(
            success=False, stdout="no", error="Command failed (exit 2)", code="ls"
        )


class TestFromRunnerPayload:
    def test_success_carries_result_and_stdout(self) -> None:
        r = SandboxExecResult.from_runner_payload(
            {"success": True, "result": "42", "stdout": "hi\n"}, code="x"
        )
        assert r == SandboxExecResult(success=True, output="42", stdout="hi\n", code="x")

    def test_failure_carries_error_and_stdout(self) -> None:
        r = SandboxExecResult.from_runner_payload(
            {"success": False, "error": "ValueError: x", "stdout": "partial"}, code="x"
        )
        assert r == SandboxExecResult(
            success=False, error="ValueError: x", stdout="partial", code="x"
        )

    def test_failure_without_error_gets_a_generic_one(self) -> None:
        r = SandboxExecResult.from_runner_payload({}, code="x")
        assert r.success is False
        assert r.error == "Unknown execution error"


def test_runner_env_round_trips_through_the_runner_variables() -> None:
    import base64

    env = runner_env("print('é')", "/ws")
    assert base64.b64decode(env["OPENDATASCI_CODE_B64"]).decode("utf-8") == "print('é')"
    assert env["OPENDATASCI_WORKSPACE"] == "/ws"
    assert set(env) == {"OPENDATASCI_CODE_B64", "OPENDATASCI_WORKSPACE"}


class _Sandbox(BaseStatelessSandbox):
    def __init__(self, result: SandboxExecResult) -> None:
        self._result = result
        self.executed: list[str] = []

    async def execute_python(self, code, on_stdout_line=None):  # type: ignore[no-untyped-def]
        self.executed.append(code)
        return self._result

    async def execute_command(self, command, on_stdout_line=None):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    @property
    def platform(self) -> str:
        return "Linux"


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


class TestOptionalCapabilities:
    """A sandbox that doesn't control the network per domain or expose ports says so."""

    def test_blocked_domains_default_to_none(self) -> None:
        assert SandboxExecResult(success=True).blocked_domains == []

    def test_network_is_not_controlled_per_domain_by_default(self) -> None:
        sandbox = _Sandbox(SandboxExecResult(success=True))
        assert not sandbox.controls_network
        assert sandbox.disallowed_domains(["data.gov"]) == []

    async def test_allowing_domains_is_refused_by_default(self) -> None:
        with pytest.raises(NotImplementedError):
            await _Sandbox(SandboxExecResult(success=True)).allow_domains(["data.gov"])

    def test_ports_are_not_exposed_by_default(self) -> None:
        assert not _Sandbox(SandboxExecResult(success=True)).can_expose_ports
