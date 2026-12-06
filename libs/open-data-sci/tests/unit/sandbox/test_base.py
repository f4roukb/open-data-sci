"""Unit tests for opendatasci.sandbox.base."""

import pytest

from opendatasci.sandbox.base import (
    ALLOWED_CLI_COMMANDS,
    BaseSandbox,
    SandboxExecResult,
    runner_env,
    validate_cli_command,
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


# ---------------------------------------------------------------------------
# validate_cli_command — allow / deny
# ---------------------------------------------------------------------------


class TestValidateCliCommandEmpty:
    def test_empty_string_rejected(self) -> None:
        assert validate_cli_command("") == "Empty command."

    def test_whitespace_only_rejected(self) -> None:
        assert validate_cli_command("   \t  ") == "Empty command."


class TestValidateCliCommandAllowlist:
    @pytest.mark.parametrize("cmd", ["ls -la", "pwd", "cat README.md", "grep foo bar.txt"])
    def test_allowed_simple_commands(self, cmd: str) -> None:
        assert validate_cli_command(cmd) is None

    def test_disallowed_command_rejected(self) -> None:
        result = validate_cli_command("rm -rf /tmp")
        assert result is not None
        assert "'rm'" in result
        assert "not allowed" in result

    def test_unknown_command_error_lists_some_permitted(self) -> None:
        result = validate_cli_command("doesnotexist")
        assert result is not None
        assert "Permitted commands include" in result

    def test_command_basename_only_validated(self) -> None:
        # ``/usr/bin/ls`` and ``ls`` must both be accepted (basename match).
        assert validate_cli_command("/usr/bin/ls") is None

    def test_command_name_case_insensitive(self) -> None:
        # Allowlist match is case-folded so ``LS`` resolves to ``ls``.
        assert validate_cli_command("LS") is None


class TestValidateCliCommandForbiddenOperators:
    @pytest.mark.parametrize("op", ["||", ";", "`", "$(", ">", "<"])
    def test_forbidden_operators_rejected(self, op: str) -> None:
        result = validate_cli_command(f"ls {op} echo hi")
        assert result is not None
        assert "not allowed" in result
        assert op in result


class TestValidateCliCommandPipelines:
    def test_pipe_segments_each_validated(self) -> None:
        # Both sides of a pipe must be in the allowlist.
        assert validate_cli_command("ls | grep foo") is None

    def test_pipe_with_disallowed_command_rejected(self) -> None:
        # ``rm`` is not in the allowlist; pipeline must reject.
        result = validate_cli_command("ls | rm foo")
        assert result is not None
        assert "'rm'" in result

    def test_and_chain_segments_each_validated(self) -> None:
        assert validate_cli_command("pwd && ls") is None

    def test_empty_pipeline_segment_rejected(self) -> None:
        # ``ls |`` leaves an empty trailing segment, which is invalid.
        result = validate_cli_command("ls |")
        assert result is not None
        assert "Empty pipeline segment" in result


class TestValidateCliCommandShlexErrors:
    def test_unbalanced_quote_reports_syntax_error(self) -> None:
        result = validate_cli_command('echo "unterminated')
        assert result is not None
        assert "Invalid command syntax" in result


class TestAllowedCliCommandsRegistry:
    def test_registry_is_frozenset(self) -> None:
        # Immutability matters because the value is module-level shared state.
        assert isinstance(ALLOWED_CLI_COMMANDS, frozenset)

    @pytest.mark.parametrize("cmd", ["ls", "grep", "cat", "jq"])
    def test_core_commands_present(self, cmd: str) -> None:
        assert cmd in ALLOWED_CLI_COMMANDS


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
