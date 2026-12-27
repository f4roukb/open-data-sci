"""Unit tests for opendatasci.sandbox.desktop — the native sandbox dependency check
and its wiring into DesktopSandboxFactory.create()."""

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from opendatasci._utils.fs_utils import (
    find_maybe_sensitive_paths,
    opendatasci_temp_dir,
    session_temp_dir,
    sessions_temp_dirs,
)
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.sandbox import desktop as desktop_module
from opendatasci.sandbox.base import (
    PAYLOAD_SENTINEL,
    StatefulExecResult,
    parse_runner_payload,
    runner_env,
)
from opendatasci.sandbox.desktop import (
    DesktopIPythonSandbox,
    DesktopSandbox,
    DesktopSandboxFactory,
    DesktopSandboxPolicy,
    _KernelDiedError,
    check_sandbox_dependencies,
)

# Captured before the fixture below replaces it in every test.
_REAL_HOST_GIT_IDENTITY = desktop_module._host_git_identity


@pytest.fixture(autouse=True)
def _isolated_sandbox_state(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Keep the real ~/.opendatasci untouched and the process-wide network
    state (allowlist, runtime manager) fresh for every test."""
    cache = tmp_path_factory.mktemp("cache")
    monkeypatch.setattr(desktop_module, "sandbox_cache_dir", lambda: cache)
    monkeypatch.setattr(desktop_module, "_manager_initialized", False)
    monkeypatch.setattr(desktop_module, "_allowed_domains", [])
    monkeypatch.setattr(desktop_module, "_host_git_identity", AsyncMock(return_value={}))
    monkeypatch.setattr(desktop_module.SandboxManager, "initialize", AsyncMock())
    monkeypatch.setattr(desktop_module.SandboxManager, "update_config", MagicMock())
    return cache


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
        with patch(
            "opendatasci.sandbox.desktop.SandboxManager.check_dependencies",
            return_value=True,
        ):
            check_sandbox_dependencies(OperatingSystem.LINUX)  # must not raise

    def test_raises_on_unsupported_platform(self) -> None:
        with (
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.check_dependencies",
                return_value=False,
            ),
            patch("sys.platform", "freebsd"),
        ):
            with pytest.raises(RuntimeError, match="not supported on platform 'freebsd'"):
                check_sandbox_dependencies(None)

    def test_raises_with_macos_install_hint(self) -> None:
        with (
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.check_dependencies",
                return_value=False,
            ),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                check_sandbox_dependencies(OperatingSystem.MACOS)
            message = str(exc_info.value)
            assert "ripgrep (rg)" in message
            assert "brew install ripgrep" in message

    def test_raises_with_linux_install_hint(self) -> None:
        with (
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.check_dependencies",
                return_value=False,
            ),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                check_sandbox_dependencies(OperatingSystem.LINUX)
            message = str(exc_info.value)
            assert "bubblewrap (bwrap)" in message
            assert "socat" in message
            assert "apt-get install" in message


# ---------------------------------------------------------------------------
# DesktopSandboxFactory.create() surfaces the check before yielding a sandbox
# ---------------------------------------------------------------------------


class TestDesktopSandboxFactoryCreate:
    async def test_create_raises_before_constructing_sandbox_when_deps_missing(self) -> None:
        factory = DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system)
        with patch(
            "opendatasci.sandbox.desktop.check_sandbox_dependencies",
            side_effect=RuntimeError("missing deps"),
        ):
            with pytest.raises(RuntimeError, match="missing deps"):
                async with factory.create(workspace=None):
                    pytest.fail("sandbox should never be yielded when dependencies are missing")

    async def test_create_yields_sandbox_when_deps_available(self) -> None:
        factory = DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system)
        with (
            patch("opendatasci.sandbox.desktop.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.desktop.DesktopSandbox") as sandbox_cls,
        ):
            sandbox_instance = MagicMock()
            sandbox_instance.close = AsyncMock()
            sandbox_cls.return_value = sandbox_instance

            async with factory.create(workspace=None) as sandbox:
                assert sandbox is sandbox_instance


class _FakePythonEnv(BasePythonEnv):
    def __init__(self, packages: frozenset[str] = frozenset(), *, ready: bool = True) -> None:
        self.ensure_calls = 0
        self.ready = ready
        self.packages = packages

    @property
    def python_executable(self) -> Path:
        return Path("/envs/default/bin/python")

    async def is_ready(self) -> bool:
        return self.ready

    async def ensure(self, on_output: Callable[[str], None] | None = None) -> None:
        self.ensure_calls += 1

    async def installed_packages(self) -> frozenset[str]:
        return self.packages

    async def install(self, requirements: Sequence[str]) -> str:
        return ""


class TestPythonExecutable:
    async def test_runs_code_with_the_given_interpreter(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None,
            python_executable=Path("/envs/x/bin/python"),
            operating_system=OpenDataSciConfig().operating_system,
        )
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
                    "opendatasci.sandbox.desktop.SandboxManager.wrap_with_sandbox",
                    AsyncMock(return_value="wrapped"),
                ) as wrap,
            ):
                result = await sandbox.execute_python("pass")

            assert result.success
            assert wrap.await_args.args[0].startswith("/envs/x/bin/python ")
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_defaults_to_the_host_interpreter(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            assert sandbox._policy.python_executable == Path(sys.executable)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_factory_uses_the_environments_interpreter(self) -> None:
        python_env = _FakePythonEnv()
        factory = DesktopSandboxFactory(
            python_env=python_env, operating_system=OpenDataSciConfig().operating_system
        )
        with (
            patch("opendatasci.sandbox.desktop.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.desktop.DesktopSandbox") as sandbox_cls,
        ):
            sandbox_cls.return_value.close = AsyncMock()

            async with factory.create(workspace=None):
                pass

        assert sandbox_cls.call_args.kwargs["python_executable"] == python_env.python_executable

    async def test_factory_never_builds_the_environment(self) -> None:
        python_env = _FakePythonEnv(ready=False)
        factory = DesktopSandboxFactory(
            python_env=python_env, operating_system=OpenDataSciConfig().operating_system
        )
        with patch("opendatasci.sandbox.desktop.check_sandbox_dependencies"):
            with pytest.raises(PythonEnvSetupError, match="not set up"):
                async with factory.create(workspace=None):
                    pass

        assert python_env.ensure_calls == 0

    @pytest.mark.parametrize(
        ("packages", "expected"),
        [
            (frozenset({"numpy"}), False),
            (frozenset({"numpy", "torch"}), True),
            (frozenset({"jax"}), True),
        ],
    )
    async def test_factory_exposes_accelerators_when_the_environment_has_a_framework(
        self, packages: frozenset[str], expected: bool
    ) -> None:
        factory = DesktopSandboxFactory(
            python_env=_FakePythonEnv(packages),
            operating_system=OpenDataSciConfig().operating_system,
        )
        with (
            patch("opendatasci.sandbox.desktop.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.desktop.DesktopSandbox") as sandbox_cls,
        ):
            sandbox_cls.return_value.close = AsyncMock()
            async with factory.create(workspace=None):
                pass

        assert sandbox_cls.call_args.kwargs["expose_accelerators"] is expected

    async def test_without_an_environment_accelerators_follow_the_host_frameworks(self) -> None:
        factory = DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system)
        with (
            patch("opendatasci.sandbox.desktop.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.desktop.DesktopSandbox") as sandbox_cls,
            patch(
                "opendatasci.sandbox.desktop.host_has_deep_learning_framework",
                return_value=True,
            ),
        ):
            sandbox_cls.return_value.close = AsyncMock()
            async with factory.create(workspace=None):
                pass

        assert sandbox_cls.call_args.kwargs["expose_accelerators"] is True

    @pytest.mark.parametrize("expose", [True, False])
    async def test_only_exposes_accelerators_when_asked(self, expose: bool) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None,
            expose_accelerators=expose,
            operating_system=OpenDataSciConfig().operating_system,
        )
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
                    "opendatasci.sandbox.desktop.SandboxManager.wrap_with_sandbox",
                    AsyncMock(return_value="wrapped"),
                ),
                patch(
                    "opendatasci.sandbox.desktop._expose_accelerators",
                    return_value="injected",
                ) as inject,
            ):
                await sandbox.execute_python("pass")

            assert inject.called is expose
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_factory_without_an_environment_uses_the_host_interpreter(self) -> None:
        factory = DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system)
        with (
            patch("opendatasci.sandbox.desktop.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.desktop.DesktopSandbox") as sandbox_cls,
        ):
            sandbox_cls.return_value.close = AsyncMock()

            async with factory.create(workspace=None):
                pass

        assert sandbox_cls.call_args.kwargs["python_executable"] is None


# ---------------------------------------------------------------------------
# DesktopSandbox._run_subprocess: cancellation must not orphan the spawned process
# ---------------------------------------------------------------------------


class TestCommands:
    async def _run(self, command: str, **kwargs: object) -> tuple[DesktopSandbox, AsyncMock]:
        sandbox = DesktopSandbox(
            workspace_path=None,
            python_executable=Path("/envs/x/bin/python"),
            operating_system=OpenDataSciConfig().operating_system,
        )
        run = AsyncMock(return_value=("out", "", 0))
        with (
            patch.object(sandbox, "_ensure_initialized", AsyncMock()),
            patch.object(sandbox, "_run_subprocess", run),
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.wrap_with_sandbox",
                AsyncMock(side_effect=lambda command, **_: command),
            ),
        ):
            result = await sandbox.execute_command(command, **kwargs)  # type: ignore[arg-type]
        shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)
        assert result.success
        return sandbox, run

    async def test_any_command_runs_including_python_code(self) -> None:
        command = "python3 -c 'import sys; print(1 > 0)' && cat < data.csv"
        _, run = await self._run(command)
        assert run.await_args.args[0] == command

    async def test_python_finds_the_environments_interpreter_first(self) -> None:
        _, run = await self._run("python3 --version")
        path = run.await_args.kwargs["env"]["PATH"]
        assert path.split(os.pathsep)[0] == "/envs/x/bin"

    async def test_output_lines_can_be_streamed(self) -> None:
        on_line = AsyncMock()
        _, run = await self._run("ls", on_stdout_line=on_line)
        assert run.await_args.kwargs["on_stdout_line"] is on_line

    @pytest.mark.parametrize(
        ("system", "name"),
        [
            (OperatingSystem.LINUX, "Linux"),
            (OperatingSystem.MACOS, "macOS"),
            (OperatingSystem.WINDOWS, "Windows (Git Bash)"),
        ],
    )
    def test_names_its_platform(self, tmp_path: Path, system: OperatingSystem, name: str) -> None:
        assert DesktopSandbox(tmp_path, operating_system=system).platform == name


class TestRunSubprocessCancellation:
    async def test_cancellation_terminates_process_tree_before_propagating(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            proc = _mock_proc(stdout_lines=[])
            proc.stdout.readline = AsyncMock(side_effect=asyncio.CancelledError())

            with (
                patch(
                    "opendatasci.sandbox.desktop.asyncio.create_subprocess_shell",
                    AsyncMock(return_value=proc),
                ),
                patch(
                    "opendatasci.sandbox.desktop.terminate_process_tree", AsyncMock()
                ) as terminate_mock,
            ):
                with pytest.raises(asyncio.CancelledError):
                    await sandbox._run_subprocess("echo hi", env={}, cwd=".")

                terminate_mock.assert_awaited_once_with(proc)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_timeout_still_terminates_process_tree(self) -> None:
        """Regression guard: the pre-existing timeout path must keep working
        alongside the new cancellation handling."""
        sandbox = DesktopSandbox(
            workspace_path=None,
            command_timeout=0.01,
            operating_system=OpenDataSciConfig().operating_system,
        )
        try:
            proc = _mock_proc(stdout_lines=[])

            async def _hang(*args: object, **kwargs: object) -> bytes:
                await asyncio.sleep(10)
                return b""

            proc.stdout.readline = _hang

            with (
                patch(
                    "opendatasci.sandbox.desktop.asyncio.create_subprocess_shell",
                    AsyncMock(return_value=proc),
                ),
                patch(
                    "opendatasci.sandbox.desktop.terminate_process_tree", AsyncMock()
                ) as terminate_mock,
            ):
                with pytest.raises(TimeoutError):
                    await sandbox._run_subprocess("echo hi", env={}, cwd=".")

                terminate_mock.assert_awaited_once_with(proc)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


class TestRunSubprocessStdin:
    async def test_commands_get_no_stdin(self) -> None:
        # Not the TUI's terminal: a prompting command would hang on it or
        # steal the user's keystrokes.
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            spawn = AsyncMock(return_value=_mock_proc(stdout_lines=[]))
            with patch("opendatasci.sandbox.desktop.asyncio.create_subprocess_shell", spawn):
                await sandbox._run_subprocess("cat", env={}, cwd=".")
            assert spawn.await_args.kwargs["stdin"] == asyncio.subprocess.DEVNULL
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# DesktopSandbox._drain_stdout / _run_subprocess: streaming stdout into a
# per-line callback (the mechanism a background task's push_activity hooks
# into) while still returning the full transcript.
# ---------------------------------------------------------------------------


class TestDrainStdout:
    async def test_forwards_each_line_to_callback_in_order(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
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
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_payload_sentinel_line_is_not_forwarded(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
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
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_lines_after_sentinel_are_still_captured_but_not_forwarded(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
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
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_no_callback_still_returns_full_text(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[b"a\n", b"b\n", b""])

            text = await sandbox._drain_stdout(stream, None)

            assert text == "a\nb\n"
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_blank_lines_are_not_forwarded(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[b"\n", b"real\n", b""])
            seen: list[str] = []

            async def _on_line(line: str) -> None:
                seen.append(line)

            await sandbox._drain_stdout(stream, _on_line)

            assert seen == ["real"]
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


class TestRunSubprocessStreaming:
    async def test_streams_lines_and_returns_full_stdout_and_returncode(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            proc = _mock_proc(stdout_lines=[b"one\n", b"two\n"], returncode=0)
            seen: list[str] = []

            async def _on_line(line: str) -> None:
                seen.append(line)

            with patch(
                "opendatasci.sandbox.desktop.asyncio.create_subprocess_shell",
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
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_stderr_is_drained_independently_of_stdout(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            proc = _mock_proc(stdout_lines=[b"out\n"], stderr=b"warn", returncode=1)

            with patch(
                "opendatasci.sandbox.desktop.asyncio.create_subprocess_shell",
                AsyncMock(return_value=proc),
            ):
                stdout_str, stderr_str, returncode = await sandbox._run_subprocess(
                    "echo hi", env={}, cwd="."
                )

            assert stdout_str == "out"
            assert stderr_str == "warn"
            assert returncode == 1
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_no_callback_omits_forwarding_but_keeps_full_stdout(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            proc = _mock_proc(stdout_lines=[b"quiet output\n"])

            with patch(
                "opendatasci.sandbox.desktop.asyncio.create_subprocess_shell",
                AsyncMock(return_value=proc),
            ):
                stdout_str, _, _ = await sandbox._run_subprocess("echo hi", env={}, cwd=".")

            assert stdout_str == "quiet output"
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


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
    def _config(sandbox: DesktopSandbox) -> dict:
        with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
            return sandbox._policy.config()  # type: ignore[return-value]

    @classmethod
    def _filesystem(cls, sandbox: DesktopSandbox) -> dict:
        return cls._config(sandbox)["filesystem"]

    def test_config_denies_writes_to_opendatasci(self, tmp_path: Path) -> None:
        sandbox = DesktopSandbox(
            workspace_path=tmp_path, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            filesystem = self._filesystem(sandbox)
            assert str(tmp_path / ".opendatasci") in filesystem["deny_write"]
            assert str(tmp_path) in filesystem["allow_write"]
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_opendatasci_exists_so_the_deny_rule_applies(self, tmp_path: Path) -> None:
        # The sandbox runtime skips deny rules for paths that don't exist yet.
        sandbox = DesktopSandbox(
            workspace_path=tmp_path, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            self._filesystem(sandbox)
            assert (tmp_path / ".opendatasci").is_dir()
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_its_python_env_is_readable_even_under_a_home_dotdir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        env = tmp_path / ".opendatasci" / "pyenvs" / "default"
        (env / "bin").mkdir(parents=True)
        sandbox = DesktopSandbox(
            workspace_path=None,
            python_executable=env / "bin" / "python",
            operating_system=OpenDataSciConfig().operating_system,
        )
        try:
            deny_read = self._filesystem(sandbox)["deny_read"]
            assert not any(str(env).startswith(path) for path in deny_read)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


class TestSessionsAreIsolated:
    """A sandbox's code sees its own session's temp folder, of all OpenDataSci's."""

    @pytest.fixture(autouse=True)
    def _system_tmp(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    @staticmethod
    def _filesystem(sandbox: DesktopSandbox) -> dict:
        return TestInternalStateIsReadOnly._filesystem(sandbox)

    def test_its_folder_is_in_the_sessions(self) -> None:
        session = session_temp_dir("s")
        sandbox = DesktopSandbox(
            session_temp_dir=session, operating_system=OpenDataSciConfig().operating_system
        )
        assert sandbox._policy.session_dir.parent == session / "sandboxes"
        sandbox._policy.remove()
        assert session.is_dir()
        assert not sandbox._policy.session_dir.exists()

    def test_without_a_session_it_gets_a_folder_removed_with_it(self) -> None:
        sandbox = DesktopSandbox(operating_system=OpenDataSciConfig().operating_system)
        own = sandbox._policy.session_temp_dir
        assert own in sessions_temp_dirs()
        sandbox._policy.remove()
        assert not own.exists()

    def test_hides_what_sessions_share_and_each_other_session(self) -> None:
        sandbox = DesktopSandbox(
            session_temp_dir=session_temp_dir("s"),
            operating_system=OpenDataSciConfig().operating_system,
        )
        self._filesystem(sandbox)
        later = session_temp_dir("later")  # seen although the rules were built before
        filesystem = self._filesystem(sandbox)
        for rule in ("deny_read", "deny_write"):
            assert {str(later), str(opendatasci_temp_dir())} <= set(filesystem[rule])
            assert str(sandbox._policy.session_temp_dir) not in filesystem[rule]

    async def test_linux_mounts_nothing_more(self) -> None:
        # Its own session's folder isn't in a hidden one: nothing to show again.
        sandbox = DesktopSandbox(
            session_temp_dir=session_temp_dir("s"), operating_system=OperatingSystem.LINUX
        )
        wrap = AsyncMock(return_value="bwrap --tmpfs /x --dev /dev -- bash -c true")
        with patch.object(desktop_module.SandboxManager, "wrap_with_sandbox", wrap):
            wrapped = await sandbox._policy.wrap("true")
        assert wrapped == "bwrap --tmpfs /x --dev /dev -- bash -c true"


# ---------------------------------------------------------------------------
# Pinned behaviour: what each kind of execution is given (refactor safety net)
# ---------------------------------------------------------------------------


class TestPinnedBehaviour:
    """How ``execute_python`` and ``execute_command`` run: config, wrapping, env, timeouts."""

    @pytest.fixture
    def sandbox(self, tmp_path: Path) -> Iterator[DesktopSandbox]:
        sandbox = DesktopSandbox(
            workspace_path=tmp_path,
            python_executable=Path("/envs/x/bin/python"),
            operating_system=OpenDataSciConfig().operating_system,
        )
        yield sandbox
        shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    @staticmethod
    def _config(sandbox: DesktopSandbox) -> dict:
        with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
            return sandbox._policy.config()  # type: ignore[return-value]

    @staticmethod
    async def _run(
        sandbox: DesktopSandbox, method: str, arg: str, run: AsyncMock
    ) -> tuple[AsyncMock, object]:
        wrap = AsyncMock(side_effect=lambda command, **_: f"WRAPPED[{command}]")
        with (
            patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict),
            patch.object(sandbox, "_ensure_initialized", AsyncMock()),
            patch.object(sandbox, "_run_subprocess", run),
            patch("opendatasci.sandbox.desktop.SandboxManager.wrap_with_sandbox", wrap),
        ):
            result = await getattr(sandbox, method)(arg)
        return wrap, result

    def test_filesystem_policy(
        self, sandbox: DesktopSandbox, tmp_path: Path, _isolated_sandbox_state: Path
    ) -> None:
        cache = _isolated_sandbox_state
        filesystem = self._config(sandbox)["filesystem"]
        hidden = str(opendatasci_temp_dir())
        assert filesystem == {
            "deny_read": [
                *find_maybe_sensitive_paths(Path("/envs/x/bin/python"), readable=[cache]),
                hidden,
            ],
            "allow_write": [str(tmp_path), str(sandbox._policy.session_dir), str(cache)],
            "deny_write": [str(tmp_path / ".opendatasci"), hidden],
        }

    def test_temporary_files_go_to_the_session_folder(
        self, sandbox: DesktopSandbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The host's temp folders aren't writable in the sandbox; without this,
        # tempfile falls back to the working directory: the user's workspace.
        for name in ("TMPDIR", "TEMP", "TMP"):
            monkeypatch.setenv(name, "/not/writable")
        env = sandbox._policy.env()
        session = str(sandbox._policy.session_dir)
        assert (env["TMPDIR"], env["TEMP"], env["TMP"]) == (session, session, session)

    async def test_python_runs_the_runner_in_the_workspace(
        self, sandbox: DesktopSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        run = AsyncMock(return_value=(f'{PAYLOAD_SENTINEL}{{"success": true}}', "", 0))
        wrap, result = await self._run(sandbox, "execute_python", "print(1)", run)
        assert result.success  # type: ignore[attr-defined]
        assert wrap.await_args.args[0] == f"/envs/x/bin/python {sandbox._runner_path}"
        assert wrap.await_args.kwargs["custom_config"] == self._config(sandbox)
        assert run.await_args.args[0] == f"WRAPPED[/envs/x/bin/python {sandbox._runner_path}]"
        assert run.await_args.kwargs["cwd"] == str(tmp_path)
        env = run.await_args.kwargs["env"]
        assert {**env, **runner_env("print(1)", str(tmp_path))} == env
        assert "OPENAI_API_KEY" not in env

    async def test_commands_run_as_given_in_the_workspace(
        self, sandbox: DesktopSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        run = AsyncMock(return_value=("out", "", 0))
        wrap, result = await self._run(sandbox, "execute_command", "ls -la", run)
        assert result.success  # type: ignore[attr-defined]
        assert wrap.await_args.args[0] == "ls -la"
        assert wrap.await_args.kwargs["custom_config"] == self._config(sandbox)
        assert run.await_args.args[0] == "WRAPPED[ls -la]"
        assert run.await_args.kwargs["cwd"] == str(tmp_path)
        assert "OPENAI_API_KEY" not in run.await_args.kwargs["env"]

    @pytest.mark.parametrize(
        ("method", "arg", "message"),
        [
            ("execute_python", "print(1)", "TimeoutError: execution timed out after 7s"),
            ("execute_command", "sleep 99", "TimeoutError: command timed out after 7s"),
        ],
    )
    async def test_timeouts_are_reported(
        self, tmp_path: Path, method: str, arg: str, message: str
    ) -> None:
        sandbox = DesktopSandbox(
            workspace_path=tmp_path,
            command_timeout=7,
            operating_system=OpenDataSciConfig().operating_system,
        )
        try:
            _, result = await self._run(sandbox, method, arg, AsyncMock(side_effect=TimeoutError))
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)
        assert not result.success  # type: ignore[attr-defined]
        assert result.error == message  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        ("method", "arg", "stdout"),
        [
            ("execute_python", "print(1)", f'{PAYLOAD_SENTINEL}{{"success": true}}'),
            ("execute_command", "python3 train.py", "out"),
        ],
    )
    @pytest.mark.parametrize("expose", [True, False])
    async def test_both_pass_accelerators_through_when_exposed(
        self, tmp_path: Path, method: str, arg: str, stdout: str, expose: bool
    ) -> None:
        sandbox = DesktopSandbox(
            workspace_path=tmp_path,
            expose_accelerators=expose,
            operating_system=OpenDataSciConfig().operating_system,
        )
        run = AsyncMock(return_value=(stdout, "", 0))
        try:
            with patch(
                "opendatasci.sandbox.desktop._expose_accelerators",
                side_effect=lambda wrapped, operating_system, temp_dir: f"GPU[{wrapped}]",
            ):
                await self._run(sandbox, method, arg, run)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)
        assert run.await_args.args[0].startswith("GPU[") is expose


class TestAccelerators:
    """How code gets the GPU/NPU through each system's sandbox."""

    @pytest.fixture(autouse=True)
    def _warned(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(desktop_module, "_ACCELERATOR_WARNING_EMITTED", False)

    def test_macos_leaves_an_unexpected_profile_alone(self, tmp_path: Path) -> None:
        command = "sandbox-exec -p x"
        exposed = desktop_module._expose_accelerators(command, OperatingSystem.MACOS, tmp_path)
        assert exposed == command

    def test_linux_binds_the_devices(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(
            desktop_module, "discover_accelerator_devices", lambda: ["/dev/nvidia0"]
        )
        with pytest.warns(RuntimeWarning, match="/dev/nvidia0"):
            exposed = desktop_module._expose_accelerators(
                "bwrap --dev /dev -- bash -c true", OperatingSystem.LINUX, tmp_path
            )
        assert exposed == ("bwrap --dev /dev --dev-bind /dev/nvidia0 /dev/nvidia0 -- bash -c true")

    @pytest.mark.parametrize("expose", [True, False])
    def test_jax_shares_the_gpus_memory(self, tmp_path: Path, expose: bool) -> None:
        policy = DesktopSandboxPolicy(
            tmp_path,
            expose_accelerators=expose,
            operating_system=OpenDataSciConfig().operating_system,
        )
        assert policy.env().get("XLA_PYTHON_CLIENT_PREALLOCATE") == ("false" if expose else None)
        policy.remove()


# ---------------------------------------------------------------------------
# Network: one allowlist for the process, grown by approval; blocked hosts reported
# ---------------------------------------------------------------------------


@pytest.fixture
def sandbox(tmp_path: Path) -> Iterator[DesktopSandbox]:
    sandbox = DesktopSandbox(
        workspace_path=tmp_path,
        python_executable=Path("/envs/x/bin/python"),
        allowed_domains=["github.com", "*.hf.co"],
        operating_system=OpenDataSciConfig().operating_system,
    )
    yield sandbox
    shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


def _network(policy: DesktopSandboxPolicy) -> dict:
    with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
        return policy.config()["network"]  # type: ignore[index]


class TestNetwork:
    def test_code_reaches_only_the_allowed_domains_and_may_serve_locally(
        self, sandbox: DesktopSandbox
    ) -> None:
        assert _network(sandbox._policy) == {
            "allowed_domains": ["github.com", "*.hf.co"],
            "denied_domains": [],
            # macOS: lets a server bind localhost, where the user can open it.
            "allow_local_binding": True,
        }

    def test_with_no_domain_allowed_requests_still_go_through_the_filter(
        self, tmp_path: Path
    ) -> None:
        # The runtime sends code's requests through its filtering proxy only when
        # some domain is allowed; without it they fail before the filter, and the
        # run can't say what was blocked. A reserved name keeps it wired.
        bare = DesktopSandbox(
            workspace_path=tmp_path, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            assert _network(bare._policy)["allowed_domains"] == ["nothing.invalid"]
            assert bare.disallowed_domains(["nothing.invalid"]) == ["nothing.invalid"]
        finally:
            shutil.rmtree(bare._policy.session_dir, ignore_errors=True)

    def test_the_sandbox_controls_network_per_domain(self, sandbox: DesktopSandbox) -> None:
        assert sandbox.controls_network

    @pytest.mark.parametrize(
        ("domain", "allowed"),
        [
            ("github.com", True),
            ("api.github.com", False),  # no wildcard for github.com
            ("cdn.hf.co", True),
            ("cas-bridge.xethub.hf.co", True),
            ("hf.co", False),  # *.hf.co is subdomains only, as in the runtime
            ("GitHub.com", True),
            ("data.gov", False),
        ],
    )
    def test_disallowed_domains_follow_the_runtimes_patterns(
        self, sandbox: DesktopSandbox, domain: str, allowed: bool
    ) -> None:
        assert sandbox.disallowed_domains([domain]) == ([] if allowed else [domain])

    async def test_allowed_domains_apply_to_every_sandbox_in_the_process(
        self, sandbox: DesktopSandbox, tmp_path: Path
    ) -> None:
        other = DesktopSandbox(
            workspace_path=tmp_path, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            await sandbox.allow_domains(["data.gov"])
            assert other.disallowed_domains(["data.gov", "github.com"]) == []
            assert "data.gov" in _network(other._policy)["allowed_domains"]
        finally:
            shutil.rmtree(other._policy.session_dir, ignore_errors=True)

    async def test_allowing_a_domain_updates_the_running_runtime(
        self, sandbox: DesktopSandbox
    ) -> None:
        with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
            await sandbox._policy.prepare()
            await sandbox.allow_domains(["data.gov"])
        config = desktop_module.SandboxManager.update_config.call_args.args[0]
        assert "data.gov" in config["network"]["allowed_domains"]

    async def test_preparing_registers_its_domains_and_a_blocked_host_recorder(
        self, sandbox: DesktopSandbox
    ) -> None:
        with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
            await sandbox._policy.prepare()
        initialize = desktop_module.SandboxManager.initialize
        assert initialize.await_args.args[0]["network"]["allowed_domains"] == [
            "github.com",
            "*.hf.co",
        ]
        assert initialize.await_args.kwargs["sandbox_ask_callback"] is not None

    @pytest.mark.parametrize(
        ("method", "arg", "stdout"),
        [
            ("execute_python", "print(1)", f'{PAYLOAD_SENTINEL}{{"success": true}}'),
            ("execute_command", "curl https://data.gov", "out"),
        ],
    )
    async def test_hosts_blocked_while_running_are_reported(
        self, sandbox: DesktopSandbox, method: str, arg: str, stdout: str
    ) -> None:
        with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
            await sandbox._policy.prepare()
        ask = desktop_module.SandboxManager.initialize.await_args.kwargs["sandbox_ask_callback"]

        runs = 0

        async def run(*args: object, **kwargs: object) -> tuple[str, str, int]:
            nonlocal runs
            runs += 1
            if runs == 1:  # only the first run tries unapproved hosts
                assert await ask(SimpleNamespace(host="data.gov", port=443)) is False
                await ask(SimpleNamespace(host="kaggle.com", port=443))
                await ask(SimpleNamespace(host="data.gov", port=80))
            return stdout, "", 0

        with (
            patch.object(sandbox, "_run_subprocess", side_effect=run),
            patch.object(sandbox._policy, "wrap", AsyncMock(return_value="wrapped")),
        ):
            first = await getattr(sandbox, method)(arg)
            second = await getattr(sandbox, method)(arg)
        assert first.blocked_domains == ["data.gov", "kaggle.com"]
        assert second.blocked_domains == []  # each run reports only its own

    async def test_a_run_reports_nothing_when_nothing_was_blocked(
        self, sandbox: DesktopSandbox
    ) -> None:
        with (
            patch.object(sandbox, "_run_subprocess", AsyncMock(return_value=("out", "", 0))),
            patch.object(sandbox._policy, "wrap", AsyncMock(return_value="wrapped")),
            patch.object(sandbox, "_ensure_initialized", AsyncMock()),
        ):
            result = await sandbox.execute_command("ls")
        assert result.blocked_domains == []


# ---------------------------------------------------------------------------
# Tools find their configuration in folders the sandbox owns
# ---------------------------------------------------------------------------


class TestToolConfiguration:
    def test_caches_persist_in_the_sandbox_cache_folder(
        self, sandbox: DesktopSandbox, _isolated_sandbox_state: Path
    ) -> None:
        cache = _isolated_sandbox_state
        env = sandbox._policy.env()
        assert env["XDG_CACHE_HOME"] == str(cache)  # Hugging Face, PyTorch, pip, ...
        assert env["MPLCONFIGDIR"] == str(cache / "matplotlib")

    async def test_git_gets_a_global_config_with_only_the_users_identity(
        self, sandbox: DesktopSandbox
    ) -> None:
        desktop_module._host_git_identity.return_value = {  # type: ignore[attr-defined]
            "name": "Ada Lovelace",
            "email": "ada@example.com",
        }
        await sandbox._policy.prepare()
        env = sandbox._policy.env()
        gitconfig = Path(env["GIT_CONFIG_GLOBAL"])
        assert gitconfig.parent == sandbox._policy.session_dir
        assert gitconfig.read_text() == (
            "[user]\n\tname = Ada Lovelace\n\temail = ada@example.com\n"
        )
        assert env["GIT_TERMINAL_PROMPT"] == "0"  # fail, don't wait for a password

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
    @pytest.mark.parametrize("name", ['Ada "The Countess" #1', "Ada; Lovelace", "  Ada \\ L  "])
    async def test_names_git_would_misread_are_quoted(
        self, sandbox: DesktopSandbox, name: str
    ) -> None:
        desktop_module._host_git_identity.return_value = {"name": name}  # type: ignore[attr-defined]
        await sandbox._policy.prepare()
        read = subprocess.run(
            ["git", "config", "--file", str(sandbox._policy.gitconfig_path), "user.name"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert read.stdout == name + "\n"

    async def test_without_an_identity_git_still_gets_an_empty_config(
        self, sandbox: DesktopSandbox
    ) -> None:
        await sandbox._policy.prepare()
        assert Path(sandbox._policy.env()["GIT_CONFIG_GLOBAL"]).read_text() == ""

    async def test_the_host_identity_is_read_with_git_itself(self) -> None:
        async def fake_exec(*argv: str, **kwargs: object) -> MagicMock:
            proc = MagicMock()
            value = {"user.name": b"Ada\n", "user.email": b""}[argv[-1]]
            proc.communicate = AsyncMock(return_value=(value, b""))
            proc.returncode = 0 if value else 1
            return proc

        with patch("opendatasci.sandbox.desktop.asyncio.create_subprocess_exec", fake_exec):
            assert await _REAL_HOST_GIT_IDENTITY() == {"name": "Ada"}

    async def test_a_host_without_git_has_no_identity(self) -> None:
        with patch(
            "opendatasci.sandbox.desktop.asyncio.create_subprocess_exec",
            AsyncMock(side_effect=FileNotFoundError),
        ):
            assert await _REAL_HOST_GIT_IDENTITY() == {}


# ---------------------------------------------------------------------------
# Exposing a port: a server the command starts, reachable on the host's localhost
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class TestExposePort:
    async def _serve(
        self, sandbox: DesktopSandbox, port: int, system: OperatingSystem = OperatingSystem.LINUX
    ) -> tuple[AsyncMock, AsyncMock, object]:
        wrap = AsyncMock(side_effect=lambda command: f"WRAPPED[{command}]")
        run = AsyncMock(return_value=("", "", 0))
        with (
            patch.object(sandbox, "_ensure_initialized", AsyncMock()),
            patch.object(sandbox, "_run_subprocess", run),
            patch.object(sandbox._policy, "wrap", wrap),
            patch.object(sandbox._policy, "operating_system", system),
        ):
            result = await sandbox.execute_command("streamlit run app.py", expose_port=port)
        return wrap, run, result

    def test_the_desktop_sandbox_can_expose_ports(self, sandbox: DesktopSandbox) -> None:
        assert sandbox.can_expose_ports

    async def test_linux_relays_a_host_socket_to_the_server_inside(
        self, sandbox: DesktopSandbox
    ) -> None:
        port = _free_port()
        wrap, run, result = await self._serve(sandbox, port)
        assert result.success  # type: ignore[attr-defined]
        [fd] = run.await_args.kwargs["pass_fds"]
        forwarder = sandbox._policy.session_dir / "port_forwarder.py"
        assert wrap.await_args.args[0] == (
            f"/envs/x/bin/python -I {forwarder} {fd} {port} & streamlit run app.py"
        )

    async def test_the_host_socket_listens_on_localhost_only_while_it_runs(
        self, sandbox: DesktopSandbox
    ) -> None:
        port = _free_port()
        seen: list[tuple[str, int]] = []

        async def run(*args: object, pass_fds: tuple[int, ...], **kwargs: object) -> tuple:
            listener = socket.socket(fileno=os.dup(pass_fds[0]))
            seen.append(listener.getsockname())
            listener.close()
            return "", "", 0

        with (
            patch.object(sandbox, "_ensure_initialized", AsyncMock()),
            patch.object(sandbox, "_run_subprocess", side_effect=run),
            patch.object(sandbox._policy, "wrap", AsyncMock(side_effect=lambda c: c)),
            patch.object(sandbox._policy, "operating_system", OperatingSystem.LINUX),
        ):
            await sandbox.execute_command("serve", expose_port=port)
        assert seen == [("127.0.0.1", port)]
        with socket.socket() as again:  # released afterwards
            again.bind(("127.0.0.1", port))

    async def test_a_port_already_in_use_is_reported_without_running(
        self, sandbox: DesktopSandbox
    ) -> None:
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            _, run, result = await self._serve(sandbox, busy.getsockname()[1])
        assert not result.success  # type: ignore[attr-defined]
        assert "already in use" in result.error  # type: ignore[attr-defined]
        run.assert_not_awaited()

    async def test_macos_needs_no_relay(self, sandbox: DesktopSandbox) -> None:
        # sandbox-exec shares the host's network: the server binds localhost itself.
        wrap, run, result = await self._serve(sandbox, _free_port(), system=OperatingSystem.MACOS)
        assert wrap.await_args.args[0] == "streamlit run app.py"
        assert run.await_args.kwargs["pass_fds"] == ()

    async def test_without_a_port_nothing_is_relayed(self, sandbox: DesktopSandbox) -> None:
        run = AsyncMock(return_value=("", "", 0))
        with (
            patch.object(sandbox, "_ensure_initialized", AsyncMock()),
            patch.object(sandbox, "_run_subprocess", run),
            patch.object(sandbox._policy, "wrap", AsyncMock(side_effect=lambda c: c)),
        ):
            await sandbox.execute_command("ls")
        assert run.await_args.args[0] == "ls"
        assert run.await_args.kwargs["pass_fds"] == ()

    async def test_subprocesses_inherit_the_passed_descriptors(self) -> None:
        sandbox = DesktopSandbox(
            workspace_path=None, operating_system=OpenDataSciConfig().operating_system
        )
        try:
            spawn = AsyncMock(return_value=_mock_proc(stdout_lines=[]))
            with patch("opendatasci.sandbox.desktop.asyncio.create_subprocess_shell", spawn):
                await sandbox._run_subprocess("cat", env={}, cwd=".", pass_fds=(7,))
            assert spawn.await_args.kwargs["pass_fds"] == (7,)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# DesktopIPythonSandbox: reading the kernel's replies
# ---------------------------------------------------------------------------


def _kernel(*lines: bytes | Exception) -> MagicMock:
    process = MagicMock()
    process.stdout.readline = AsyncMock(side_effect=lines)
    return process


class TestIPythonReplies:
    """The kernel runs for real in tests/component/test_sandbox_desktop_ipython.py."""

    async def test_replies_to_earlier_cancelled_cells_are_skipped(self) -> None:
        kernel = _kernel(
            b'{"id": 1, "execution_count": 1, "outputs": []}\n',
            b'{"id": 2, "execution_count": 2, "outputs": [{"output_type": "stream"}]}\n',
        )
        assert await DesktopIPythonSandbox._reply(kernel, 2) == StatefulExecResult(
            execution_count=2, outputs=[{"output_type": "stream"}]
        )

    @pytest.mark.parametrize(
        ("line", "message"),
        [
            (b"", "stopped"),
            (b"not json\n", "unreadable"),
            (ValueError("line too long"), "too large"),
        ],
    )
    async def test_a_kernel_that_cannot_reply_is_dead(
        self, line: bytes | Exception, message: str
    ) -> None:
        with pytest.raises(_KernelDiedError, match=message):
            await DesktopIPythonSandbox._reply(_kernel(line), 1)
