"""Unit tests for opendatasci.sandbox.srt — the native sandbox dependency check
and its wiring into SRTSandboxFactory.create()."""

import asyncio
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from opendatasci.environment.base import BaseEnvironment
from opendatasci.sandbox.base import PAYLOAD_SENTINEL, parse_runner_payload
from opendatasci.sandbox.srt import SRTSandbox, SRTSandboxFactory, check_sandbox_dependencies


def _mock_proc(stdout_lines: list[bytes], stderr: bytes = b"", returncode: int = 0) -> MagicMock:
    """Build a MagicMock standing in for asyncio.subprocess.Process, wired for
    the streaming read path _run_subprocess now uses (readline()/read()/wait()
    rather than communicate())."""
    proc = MagicMock()
    proc.stdout = MagicMock()
    proc.stdout.readline = AsyncMock(side_effect=[*stdout_lines, b""])
    proc.stderr = MagicMock()
    proc.stderr.read = AsyncMock(return_value=stderr)
    proc.wait = AsyncMock()
    proc.returncode = returncode
    return proc


# ---------------------------------------------------------------------------
# check_sandbox_dependencies
# ---------------------------------------------------------------------------


class TestCheckSandboxDependencies:
    def test_passes_when_dependencies_available(self) -> None:
        with patch("opendatasci.sandbox.srt.SandboxManager.check_dependencies", return_value=True):
            check_sandbox_dependencies()  # must not raise

    def test_raises_on_unsupported_platform(self) -> None:
        with (
            patch("opendatasci.sandbox.srt.SandboxManager.check_dependencies", return_value=False),
            patch(
                "opendatasci.sandbox.srt.SandboxManager.is_supported_platform", return_value=False
            ),
            patch("opendatasci.sandbox.srt.get_platform", return_value="windows"),
        ):
            with pytest.raises(RuntimeError, match="not supported on platform 'windows'"):
                check_sandbox_dependencies()

    def test_raises_with_macos_install_hint(self) -> None:
        with (
            patch("opendatasci.sandbox.srt.SandboxManager.check_dependencies", return_value=False),
            patch(
                "opendatasci.sandbox.srt.SandboxManager.is_supported_platform", return_value=True
            ),
            patch("opendatasci.sandbox.srt.get_platform", return_value="macos"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                check_sandbox_dependencies()
            message = str(exc_info.value)
            assert "ripgrep (rg)" in message
            assert "brew install ripgrep" in message

    def test_raises_with_linux_install_hint(self) -> None:
        with (
            patch("opendatasci.sandbox.srt.SandboxManager.check_dependencies", return_value=False),
            patch(
                "opendatasci.sandbox.srt.SandboxManager.is_supported_platform", return_value=True
            ),
            patch("opendatasci.sandbox.srt.get_platform", return_value="linux"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                check_sandbox_dependencies()
            message = str(exc_info.value)
            assert "bubblewrap (bwrap)" in message
            assert "socat" in message
            assert "apt-get install" in message


# ---------------------------------------------------------------------------
# SRTSandboxFactory.create() surfaces the check before yielding a sandbox
# ---------------------------------------------------------------------------


class TestSRTSandboxFactoryCreate:
    async def test_create_raises_before_constructing_sandbox_when_deps_missing(self) -> None:
        factory = SRTSandboxFactory()
        with patch(
            "opendatasci.sandbox.srt.check_sandbox_dependencies",
            side_effect=RuntimeError("missing deps"),
        ):
            with pytest.raises(RuntimeError, match="missing deps"):
                async with factory.create(workspace_path=None):
                    pytest.fail("sandbox should never be yielded when dependencies are missing")

    async def test_create_yields_sandbox_when_deps_available(self) -> None:
        factory = SRTSandboxFactory()
        with (
            patch("opendatasci.sandbox.srt.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.srt.SRTSandbox") as sandbox_cls,
        ):
            sandbox_instance = MagicMock()
            sandbox_instance.close = AsyncMock()
            sandbox_cls.return_value = sandbox_instance

            async with factory.create(workspace_path=None) as sandbox:
                assert sandbox is sandbox_instance


class _FakeEnvironment(BaseEnvironment):
    def __init__(self) -> None:
        self.ensure_calls = 0

    @property
    def python_executable(self) -> Path:
        return Path("/envs/default/bin/python")

    async def ensure(self) -> None:
        self.ensure_calls += 1

    async def install(self, requirements: Sequence[str]) -> str:
        return ""


class TestPythonExecutable:
    async def test_runs_code_with_the_given_interpreter(self) -> None:
        sandbox = SRTSandbox(workspace_path=None, python_executable=Path("/envs/x/bin/python"))
        payload = json.dumps({"success": True, "stdout": "", "result": None})
        try:
            with (
                patch.object(sandbox, "_ensure_initialized", AsyncMock()),
                patch.object(
                    sandbox,
                    "_run_subprocess",
                    AsyncMock(return_value=(PAYLOAD_SENTINEL + payload, "", 0)),
                ),
                patch(
                    "opendatasci.sandbox.srt.SandboxManager.wrap_with_sandbox",
                    AsyncMock(return_value="wrapped"),
                ) as wrap,
            ):
                result = await sandbox.execute("pass")

            assert result.success
            assert wrap.await_args.args[0].startswith("/envs/x/bin/python ")
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    def test_defaults_to_the_host_interpreter(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            assert sandbox._python_executable == Path(sys.executable)
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_factory_prepares_the_environment_and_uses_its_interpreter(self) -> None:
        environment = _FakeEnvironment()
        factory = SRTSandboxFactory(environment=environment)
        with (
            patch("opendatasci.sandbox.srt.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.srt.SRTSandbox") as sandbox_cls,
        ):
            sandbox_cls.return_value.close = AsyncMock()

            async with factory.create(workspace_path=None):
                pass

        assert environment.ensure_calls == 1
        assert sandbox_cls.call_args.kwargs["python_executable"] == environment.python_executable

    async def test_factory_without_an_environment_uses_the_host_interpreter(self) -> None:
        factory = SRTSandboxFactory()
        with (
            patch("opendatasci.sandbox.srt.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.srt.SRTSandbox") as sandbox_cls,
        ):
            sandbox_cls.return_value.close = AsyncMock()

            async with factory.create(workspace_path=None):
                pass

        assert sandbox_cls.call_args.kwargs["python_executable"] is None


# ---------------------------------------------------------------------------
# SRTSandbox._run_subprocess: cancellation must not orphan the spawned process
# ---------------------------------------------------------------------------


class TestRunSubprocessCancellation:
    async def test_cancellation_terminates_process_tree_before_propagating(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            proc = _mock_proc(stdout_lines=[])
            proc.stdout.readline = AsyncMock(side_effect=asyncio.CancelledError())

            with (
                patch(
                    "opendatasci.sandbox.srt.asyncio.create_subprocess_shell",
                    AsyncMock(return_value=proc),
                ),
                patch.object(sandbox, "_terminate_process_tree", AsyncMock()) as terminate_mock,
            ):
                with pytest.raises(asyncio.CancelledError):
                    await sandbox._run_subprocess("echo hi", env={}, cwd=".")

                terminate_mock.assert_awaited_once_with(proc)
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_timeout_still_terminates_process_tree(self) -> None:
        """Regression guard: the pre-existing timeout path must keep working
        alongside the new cancellation handling."""
        sandbox = SRTSandbox(workspace_path=None, command_timeout=0.01)
        try:
            proc = _mock_proc(stdout_lines=[])

            async def _hang(*args: object, **kwargs: object) -> bytes:
                await asyncio.sleep(10)
                return b""

            proc.stdout.readline = _hang

            with (
                patch(
                    "opendatasci.sandbox.srt.asyncio.create_subprocess_shell",
                    AsyncMock(return_value=proc),
                ),
                patch.object(sandbox, "_terminate_process_tree", AsyncMock()) as terminate_mock,
            ):
                with pytest.raises(TimeoutError):
                    await sandbox._run_subprocess("echo hi", env={}, cwd=".")

                terminate_mock.assert_awaited_once_with(proc)
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# SRTSandbox._drain_stdout / _run_subprocess: streaming stdout into a
# per-line callback (the mechanism a background task's push_activity hooks
# into) while still returning the full transcript.
# ---------------------------------------------------------------------------


class TestDrainStdout:
    async def test_forwards_each_line_to_callback_in_order(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[b"first\n", b"second\n", b""])
            seen: list[str] = []

            async def _on_line(line: str) -> None:
                seen.append(line)

            text = await sandbox._drain_stdout(stream, _on_line)

            assert seen == ["first", "second"]
            assert text == "first\nsecond\n"
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_payload_sentinel_line_is_not_forwarded(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            payload_line = f'{PAYLOAD_SENTINEL}{{"success": true}}\n'.encode()
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[b"progress\n", payload_line, b""])
            seen: list[str] = []

            async def _on_line(line: str) -> None:
                seen.append(line)

            text = await sandbox._drain_stdout(stream, _on_line)

            assert seen == ["progress"]
            assert PAYLOAD_SENTINEL in text
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_lines_after_sentinel_are_still_captured_but_not_forwarded(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            payload_line = f'{PAYLOAD_SENTINEL}{{"success": true}}\n'.encode()
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[payload_line, b"stray\n", b""])
            seen: list[str] = []

            async def _on_line(line: str) -> None:
                seen.append(line)

            text = await sandbox._drain_stdout(stream, _on_line)

            assert seen == []
            assert "stray" in text
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_no_callback_still_returns_full_text(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[b"a\n", b"b\n", b""])

            text = await sandbox._drain_stdout(stream, None)

            assert text == "a\nb\n"
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_blank_lines_are_not_forwarded(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[b"\n", b"real\n", b""])
            seen: list[str] = []

            async def _on_line(line: str) -> None:
                seen.append(line)

            await sandbox._drain_stdout(stream, _on_line)

            assert seen == ["real"]
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)


class TestRunSubprocessStreaming:
    async def test_streams_lines_and_returns_full_stdout_and_returncode(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            proc = _mock_proc(stdout_lines=[b"one\n", b"two\n"], returncode=0)
            seen: list[str] = []

            async def _on_line(line: str) -> None:
                seen.append(line)

            with patch(
                "opendatasci.sandbox.srt.asyncio.create_subprocess_shell",
                AsyncMock(return_value=proc),
            ):
                stdout_str, stderr_str, returncode = await sandbox._run_subprocess(
                    "echo hi", env={}, cwd=".", on_stdout_line=_on_line
                )

            assert seen == ["one", "two"]
            assert stdout_str == "one\ntwo\n".strip()
            assert stderr_str == ""
            assert returncode == 0
            proc.wait.assert_awaited_once()
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_stderr_is_drained_independently_of_stdout(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            proc = _mock_proc(stdout_lines=[b"out\n"], stderr=b"warn", returncode=1)

            with patch(
                "opendatasci.sandbox.srt.asyncio.create_subprocess_shell",
                AsyncMock(return_value=proc),
            ):
                stdout_str, stderr_str, returncode = await sandbox._run_subprocess(
                    "echo hi", env={}, cwd="."
                )

            assert stdout_str == "out"
            assert stderr_str == "warn"
            assert returncode == 1
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    async def test_no_callback_omits_forwarding_but_keeps_full_stdout(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            proc = _mock_proc(stdout_lines=[b"quiet output\n"])

            with patch(
                "opendatasci.sandbox.srt.asyncio.create_subprocess_shell",
                AsyncMock(return_value=proc),
            ):
                stdout_str, _, _ = await sandbox._run_subprocess("echo hi", env={}, cwd=".")

            assert stdout_str == "quiet output"
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# parse_runner_payload: sentinel-based parsing
# ---------------------------------------------------------------------------


class TestParseRunnerPayload:
    def test_parses_payload_after_sentinel(self) -> None:
        raw = f'{PAYLOAD_SENTINEL}{{"success": true, "result": "42"}}'
        payload = parse_runner_payload(raw)
        assert payload == {"success": True, "result": "42"}

    def test_ignores_progress_output_before_sentinel(self) -> None:
        raw = f'progress line 1\nprogress line 2\n{PAYLOAD_SENTINEL}{{"success": true}}'
        payload = parse_runner_payload(raw)
        assert payload == {"success": True}

    def test_uses_last_sentinel_occurrence_if_user_output_contains_one(self) -> None:
        raw = f'print("{PAYLOAD_SENTINEL}fake")\n{PAYLOAD_SENTINEL}{{"success": true}}'
        payload = parse_runner_payload(raw)
        assert payload == {"success": True}

    def test_raises_on_missing_sentinel(self) -> None:
        with pytest.raises(ValueError, match="no payload sentinel"):
            parse_runner_payload("just some text, no sentinel here")

    def test_raises_on_empty_stdout(self) -> None:
        with pytest.raises(ValueError, match="no stdout payload"):
            parse_runner_payload("")

    def test_raises_on_non_json_payload(self) -> None:
        with pytest.raises(ValueError, match="not valid JSON"):
            parse_runner_payload(f"{PAYLOAD_SENTINEL}not json")

    def test_raises_on_non_object_json_payload(self) -> None:
        with pytest.raises(ValueError, match="not a JSON object"):
            parse_runner_payload(f"{PAYLOAD_SENTINEL}[1, 2, 3]")


# ---------------------------------------------------------------------------
# Internal state: sandboxed code may not write to .opendatasci/
# ---------------------------------------------------------------------------


class TestInternalStateIsReadOnly:
    """``sandbox_runtime`` is stubbed in unit tests, so read the config's arguments."""

    @staticmethod
    def _filesystem(sandbox: SRTSandbox, make_config: str = "_make_config") -> dict:
        with patch("opendatasci.sandbox.srt.SandboxRuntimeConfig", side_effect=dict):
            return getattr(sandbox, make_config)()["filesystem"]

    @pytest.mark.parametrize("make_config", ["_make_config", "_make_cli_config"])
    def test_config_denies_writes_to_opendatasci(self, tmp_path: Path, make_config: str) -> None:
        sandbox = SRTSandbox(workspace_path=tmp_path)
        try:
            filesystem = self._filesystem(sandbox, make_config)
            assert filesystem["deny_write"] == [str(tmp_path / ".opendatasci")]
            assert str(tmp_path) in filesystem["allow_write"]
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    def test_opendatasci_exists_so_the_deny_rule_applies(self, tmp_path: Path) -> None:
        # The sandbox runtime skips deny rules for paths that don't exist yet.
        sandbox = SRTSandbox(workspace_path=tmp_path)
        try:
            self._filesystem(sandbox)
            assert (tmp_path / ".opendatasci").is_dir()
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)

    def test_no_workspace_denies_nothing(self) -> None:
        sandbox = SRTSandbox(workspace_path=None)
        try:
            assert self._filesystem(sandbox)["deny_write"] == []
        finally:
            shutil.rmtree(sandbox._session_dir, ignore_errors=True)
