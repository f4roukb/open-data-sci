"""Unit tests for opendatasci.sandbox._runner.

The runner is a standalone script executed as a subprocess; tests exercise it
by invoking it directly via the current interpreter and inspecting the JSON
payload it emits to stdout.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from opendatasci.sandbox.base import RUNNER_SCRIPT, parse_runner_payload, runner_env
from opendatasci.workspace.base import ARTIFACTS_PATH


def _run(code: str, workspace: str) -> dict:
    """Execute the runner script and return the parsed JSON payload."""
    result = subprocess.run(
        [sys.executable, str(RUNNER_SCRIPT)],
        capture_output=True,
        text=True,
        env={**os.environ, **runner_env(code, workspace)},
    )
    return parse_runner_payload(result.stdout, result.stderr)


@pytest.fixture()
def workspace(tmp_path):
    (tmp_path / "workspace").mkdir()
    return str(tmp_path / "workspace")


class TestRunnerSuccess:
    def test_simple_assignment(self, workspace) -> None:
        payload = _run("x = 1 + 1", workspace)
        assert payload["success"] is True

    def test_result_variable_is_captured(self, workspace) -> None:
        payload = _run("result = 42", workspace)
        assert payload["success"] is True
        assert payload["result"] == "42"

    def test_stdout_is_captured(self, workspace) -> None:
        payload = _run("print('hello')", workspace)
        assert payload["success"] is True
        assert "hello" in payload["stdout"]

    def test_var_info_populated(self, workspace) -> None:
        payload = _run("x = [1, 2, 3]", workspace)
        assert "x" in payload["var_info"]
        assert "list" in payload["var_info"]["x"]

    def test_private_vars_excluded_from_var_info(self, workspace) -> None:
        payload = _run("_private = 99", workspace)
        assert "_private" not in payload["var_info"]

    def test_save_result_helper(self, workspace) -> None:
        payload = _run("save_result('answer', 42)", workspace)
        assert payload["success"] is True
        assert "answer" in payload["saved_results"]

    def test_artifacts_directory_is_the_workspace_artifacts_folder(self, workspace) -> None:
        payload = _run("result = str(artifacts_directory)", workspace)
        assert payload["result"] == repr(str(Path(workspace) / ARTIFACTS_PATH))
        assert not (Path(workspace) / ".opendatasci").exists()


class TestRunnerNoStatePersistence:
    """Each call executes in a fresh namespace; nothing carries over."""

    def test_variable_does_not_survive_across_calls(self, workspace) -> None:
        _run("x = 10", workspace)
        payload = _run("result = x * 2", workspace)
        assert payload["success"] is False
        assert "NameError" in payload["error"]

    def test_saved_results_do_not_survive_across_calls(self, workspace) -> None:
        _run("save_result('val', 7)", workspace)
        payload = _run("x = 1", workspace)
        assert "val" not in payload["saved_results"]


class TestRunnerError:
    def test_syntax_error_returns_failure(self, workspace) -> None:
        payload = _run("def f(:\n    pass", workspace)
        assert payload["success"] is False
        assert payload["error"]

    def test_runtime_error_returns_failure(self, workspace) -> None:
        payload = _run("raise ValueError('boom')", workspace)
        assert payload["success"] is False
        assert "ValueError" in payload["error"]
        assert "boom" in payload["error"]

    def test_error_includes_traceback(self, workspace) -> None:
        payload = _run("1 / 0", workspace)
        assert "Traceback" in payload["error"]

    def test_stdout_before_error_is_preserved(self, workspace) -> None:
        payload = _run("print('before'); raise RuntimeError('after')", workspace)
        assert payload["success"] is False
        assert "before" in payload["stdout"]
