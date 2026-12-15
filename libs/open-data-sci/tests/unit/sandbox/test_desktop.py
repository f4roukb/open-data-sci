"""Unit tests for opendatasci.sandbox.desktop — the native sandbox dependency check
and its wiring into DesktopSandboxFactory.create()."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from opendatasci._utils.fs_utils import find_maybe_sensitive_paths
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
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
    _KernelDiedError,
    check_sandbox_dependencies,
)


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
            check_sandbox_dependencies()  # must not raise

    def test_raises_on_unsupported_platform(self) -> None:
        with (
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.check_dependencies",
                return_value=False,
            ),
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.is_supported_platform",
                return_value=False,
            ),
            patch("opendatasci.sandbox.desktop.get_platform", return_value="windows"),
        ):
            with pytest.raises(RuntimeError, match="not supported on platform 'windows'"):
                check_sandbox_dependencies()

    def test_raises_with_macos_install_hint(self) -> None:
        with (
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.check_dependencies",
                return_value=False,
            ),
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.is_supported_platform",
                return_value=True,
            ),
            patch("opendatasci.sandbox.desktop.get_platform", return_value="macos"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                check_sandbox_dependencies()
            message = str(exc_info.value)
            assert "ripgrep (rg)" in message
            assert "brew install ripgrep" in message

    def test_raises_with_linux_install_hint(self) -> None:
        with (
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.check_dependencies",
                return_value=False,
            ),
            patch(
                "opendatasci.sandbox.desktop.SandboxManager.is_supported_platform",
                return_value=True,
            ),
            patch("opendatasci.sandbox.desktop.get_platform", return_value="linux"),
        ):
            with pytest.raises(RuntimeError) as exc_info:
                check_sandbox_dependencies()
            message = str(exc_info.value)
            assert "bubblewrap (bwrap)" in message
            assert "socat" in message
            assert "apt-get install" in message


# ---------------------------------------------------------------------------
# DesktopSandboxFactory.create() surfaces the check before yielding a sandbox
# ---------------------------------------------------------------------------


class TestDesktopSandboxFactoryCreate:
    async def test_create_raises_before_constructing_sandbox_when_deps_missing(self) -> None:
        factory = DesktopSandboxFactory()
        with patch(
            "opendatasci.sandbox.desktop.check_sandbox_dependencies",
            side_effect=RuntimeError("missing deps"),
        ):
            with pytest.raises(RuntimeError, match="missing deps"):
                async with factory.create(workspace=None):
                    pytest.fail("sandbox should never be yielded when dependencies are missing")

    async def test_create_yields_sandbox_when_deps_available(self) -> None:
        factory = DesktopSandboxFactory()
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
        sandbox = DesktopSandbox(workspace_path=None, python_executable=Path("/envs/x/bin/python"))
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
        sandbox = DesktopSandbox(workspace_path=None)
        try:
            assert sandbox._policy.python_executable == Path(sys.executable)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_factory_uses_the_environments_interpreter(self) -> None:
        python_env = _FakePythonEnv()
        factory = DesktopSandboxFactory(python_env=python_env)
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
        factory = DesktopSandboxFactory(python_env=python_env)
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
        factory = DesktopSandboxFactory(python_env=_FakePythonEnv(packages))
        with (
            patch("opendatasci.sandbox.desktop.check_sandbox_dependencies"),
            patch("opendatasci.sandbox.desktop.DesktopSandbox") as sandbox_cls,
        ):
            sandbox_cls.return_value.close = AsyncMock()
            async with factory.create(workspace=None):
                pass

        assert sandbox_cls.call_args.kwargs["expose_accelerators"] is expected

    async def test_without_an_environment_accelerators_follow_the_host_frameworks(self) -> None:
        factory = DesktopSandboxFactory()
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
        sandbox = DesktopSandbox(workspace_path=None, expose_accelerators=expose)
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
                    "opendatasci.sandbox.desktop._inject_accelerator_devices",
                    return_value="injected",
                ) as inject,
            ):
                await sandbox.execute_python("pass")

            assert inject.called is expose
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_factory_without_an_environment_uses_the_host_interpreter(self) -> None:
        factory = DesktopSandboxFactory()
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
        sandbox = DesktopSandbox(workspace_path=None, python_executable=Path("/envs/x/bin/python"))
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

    @pytest.mark.parametrize(("platform", "name"), [("darwin", "macOS"), ("linux", "Linux")])
    def test_names_its_platform(self, platform: str, name: str) -> None:
        sandbox = DesktopSandbox(workspace_path=None)
        try:
            with patch.object(sys, "platform", platform):
                assert sandbox.platform == name
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


class TestRunSubprocessCancellation:
    async def test_cancellation_terminates_process_tree_before_propagating(self) -> None:
        sandbox = DesktopSandbox(workspace_path=None)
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
        sandbox = DesktopSandbox(workspace_path=None, command_timeout=0.01)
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


# ---------------------------------------------------------------------------
# DesktopSandbox._drain_stdout / _run_subprocess: streaming stdout into a
# per-line callback (the mechanism a background task's push_activity hooks
# into) while still returning the full transcript.
# ---------------------------------------------------------------------------


class TestDrainStdout:
    async def test_forwards_each_line_to_callback_in_order(self) -> None:
        sandbox = DesktopSandbox(workspace_path=None)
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
        sandbox = DesktopSandbox(workspace_path=None)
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
        sandbox = DesktopSandbox(workspace_path=None)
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
        sandbox = DesktopSandbox(workspace_path=None)
        try:
            stream = MagicMock()
            stream.readline = AsyncMock(side_effect=[b"a\n", b"b\n", b""])

            text = await sandbox._drain_stdout(stream, None)

            assert text == "a\nb\n"
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    async def test_blank_lines_are_not_forwarded(self) -> None:
        sandbox = DesktopSandbox(workspace_path=None)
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
        sandbox = DesktopSandbox(workspace_path=None)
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
        sandbox = DesktopSandbox(workspace_path=None)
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
        sandbox = DesktopSandbox(workspace_path=None)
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
    def _config(sandbox: DesktopSandbox, cli: bool = False) -> dict:
        with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
            return sandbox._policy.config(cli=cli)  # type: ignore[return-value]

    @classmethod
    def _filesystem(cls, sandbox: DesktopSandbox, cli: bool = False) -> dict:
        return cls._config(sandbox, cli)["filesystem"]

    def test_only_cli_commands_reach_the_network(self, tmp_path: Path) -> None:
        sandbox = DesktopSandbox(workspace_path=tmp_path)
        try:
            assert self._config(sandbox)["network"]["allowed_domains"] == []
            assert {"github.com"} <= set(
                self._config(sandbox, cli=True)["network"]["allowed_domains"]
            )
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    @pytest.mark.parametrize("cli", [False, True])
    def test_config_denies_writes_to_opendatasci(self, tmp_path: Path, cli: bool) -> None:
        sandbox = DesktopSandbox(workspace_path=tmp_path)
        try:
            filesystem = self._filesystem(sandbox, cli)
            assert filesystem["deny_write"] == [
                str(tmp_path / ".opendatasci"),
                str(_agent_messaging_dir()),
            ]
            assert str(tmp_path) in filesystem["allow_write"]
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_opendatasci_exists_so_the_deny_rule_applies(self, tmp_path: Path) -> None:
        # The sandbox runtime skips deny rules for paths that don't exist yet.
        sandbox = DesktopSandbox(workspace_path=tmp_path)
        try:
            self._filesystem(sandbox)
            assert (tmp_path / ".opendatasci").is_dir()
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_no_workspace_still_protects_agent_messaging(self) -> None:
        sandbox = DesktopSandbox(workspace_path=None)
        try:
            assert self._filesystem(sandbox)["deny_write"] == [str(_agent_messaging_dir())]
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_agent_messaging_is_unreadable_and_exists(self, tmp_path: Path) -> None:
        sandbox = DesktopSandbox(workspace_path=tmp_path)
        try:
            assert str(_agent_messaging_dir()) in self._filesystem(sandbox)["deny_read"]
            assert _agent_messaging_dir().is_dir()  # deny rules need the path to exist
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_its_python_env_is_readable_even_under_a_home_dotdir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        env = tmp_path / ".opendatasci" / "pyenvs" / "default"
        (env / "bin").mkdir(parents=True)
        sandbox = DesktopSandbox(workspace_path=None, python_executable=env / "bin" / "python")
        try:
            deny_read = self._filesystem(sandbox)["deny_read"]
            assert not any(str(env).startswith(path) for path in deny_read)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    def test_session_folder_is_in_the_desktop_session_temp_dir(self) -> None:
        from opendatasci._utils.fs_utils import desktop_session_temp_dir

        sandbox = DesktopSandbox(workspace_path=None)
        try:
            assert sandbox._policy.session_dir.parent == desktop_session_temp_dir() / "sandboxes"
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)


def _agent_messaging_dir() -> Path:
    return Path(tempfile.gettempdir()) / "opendatasci" / "agent_messaging"


# ---------------------------------------------------------------------------
# Pinned behaviour: what each kind of execution is given (refactor safety net)
# ---------------------------------------------------------------------------


class TestPinnedBehaviour:
    """How ``execute_python`` and ``execute_command`` run: config, wrapping, env, timeouts."""

    @pytest.fixture
    def sandbox(self, tmp_path: Path) -> Iterator[DesktopSandbox]:
        sandbox = DesktopSandbox(
            workspace_path=tmp_path, python_executable=Path("/envs/x/bin/python")
        )
        yield sandbox
        shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)

    @staticmethod
    def _config(sandbox: DesktopSandbox, cli: bool) -> dict:
        with patch("opendatasci.sandbox.desktop.SandboxRuntimeConfig", side_effect=dict):
            return sandbox._policy.config(cli=cli)  # type: ignore[return-value]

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

    def test_python_and_commands_share_one_filesystem_policy(
        self, sandbox: DesktopSandbox, tmp_path: Path
    ) -> None:
        messaging = str(_agent_messaging_dir())
        expected = {
            "deny_read": [*find_maybe_sensitive_paths(Path("/envs/x/bin/python")), messaging],
            "allow_write": [str(tmp_path), str(sandbox._policy.session_dir)],
            "deny_write": [str(tmp_path / ".opendatasci"), messaging],
        }
        assert self._config(sandbox, cli=False)["filesystem"] == expected
        assert self._config(sandbox, cli=True)["filesystem"] == expected

    def test_python_is_offline_and_commands_reach_only_githubs_hosts(
        self, sandbox: DesktopSandbox
    ) -> None:
        assert self._config(sandbox, cli=False)["network"] == {
            "allowed_domains": [],
            "denied_domains": [],
        }
        assert self._config(sandbox, cli=True)["network"] == {
            "allowed_domains": [
                "github.com",
                "api.github.com",
                "codeload.github.com",
                "objects.githubusercontent.com",
                "raw.githubusercontent.com",
            ],
            "denied_domains": [],
        }

    async def test_python_runs_the_runner_offline_in_the_workspace(
        self, sandbox: DesktopSandbox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        run = AsyncMock(return_value=(f'{PAYLOAD_SENTINEL}{{"success": true}}', "", 0))
        wrap, result = await self._run(sandbox, "execute_python", "print(1)", run)
        assert result.success  # type: ignore[attr-defined]
        assert wrap.await_args.args[0] == f"/envs/x/bin/python {sandbox._runner_path}"
        assert wrap.await_args.kwargs["custom_config"]["network"]["allowed_domains"] == []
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
        assert {"github.com"} <= set(
            wrap.await_args.kwargs["custom_config"]["network"]["allowed_domains"]
        )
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
        sandbox = DesktopSandbox(workspace_path=tmp_path, command_timeout=7)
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
        sandbox = DesktopSandbox(workspace_path=tmp_path, expose_accelerators=expose)
        run = AsyncMock(return_value=(stdout, "", 0))
        try:
            with patch(
                "opendatasci.sandbox.desktop._inject_accelerator_devices",
                side_effect=lambda wrapped: f"GPU[{wrapped}]",
            ):
                await self._run(sandbox, method, arg, run)
        finally:
            shutil.rmtree(sandbox._policy.session_dir, ignore_errors=True)
        assert run.await_args.args[0].startswith("GPU[") is expose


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
