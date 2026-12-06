"""Unit tests for SandboxExecResult (opendatasci.sandbox.base)."""

from opendatasci.sandbox.base import SandboxExecResult, runner_env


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
