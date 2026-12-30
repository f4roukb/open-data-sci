"""Unit tests for opendatasci.python_env.desktop.DesktopPythonEnv (uv is never run)."""

import asyncio
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest
import uv

from opendatasci.configs import OpenDataSciConfig
from opendatasci.python_env.base import PythonEnvSetupError
from opendatasci.python_env.desktop import (
    CommandResult,
    DesktopPythonEnv,
    create_desktop_python_env,
    run_command,
)
from opendatasci.python_env.requirements import UntrustedRequirementError, lock_file

UV = Path("/fake/uv")
LOCK = Path("/locks/base.txt")


class FakeRunner:
    """Records every command; fails the ones whose argv contains a ``fail_on`` token."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self._fail_on = fail_on

    async def __call__(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        on_line: Callable[[str], None] | None = None,
    ) -> CommandResult:
        await asyncio.sleep(0)  # yield, so concurrent callers can interleave
        self.calls.append((list(argv), dict(env)))
        if on_line is not None:
            on_line(f"output of {argv[1]}")
        if argv[1] == "venv":  # what the real `uv venv` does
            Path(argv[-1]).mkdir(parents=True)
        if self._fail_on and self._fail_on in argv:
            return CommandResult(returncode=1, output="boom")
        return CommandResult(returncode=0, output="ok")

    @property
    def argvs(self) -> list[list[str]]:
        return [argv for argv, _ in self.calls]


def _env(tmp_path: Path, runner: FakeRunner, **kwargs: object) -> DesktopPythonEnv:
    return DesktopPythonEnv(
        tmp_path / "env",
        uv_bin=UV,
        requirements_file=LOCK,
        python="/usr/bin/python3",
        run=runner,
        operating_system=OpenDataSciConfig().operating_system,
        **kwargs,  # type: ignore[arg-type]
    )


class TestEnsure:
    async def test_creates_venv_then_installs_the_locked_requirements(self, tmp_path: Path) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)

        await env.ensure()

        venv_cmd, install_cmd = runner.argvs
        assert venv_cmd == [str(UV), "venv", "--python", "/usr/bin/python3", str(tmp_path / "env")]
        assert install_cmd[:4] == [str(UV), "pip", "install", "--python"]
        assert install_cmd[4] == str(env.python_executable)
        assert "--only-binary" in install_cmd and ":all:" in install_cmd
        assert install_cmd[-2:] == ["-r", str(LOCK)]

    async def test_is_a_no_op_once_ready(self, tmp_path: Path) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)
        await env.ensure()
        runner.calls.clear()

        await env.ensure()
        await _env(tmp_path, runner).ensure()  # a fresh instance sees the same environment

        assert runner.calls == []

    async def test_concurrent_callers_create_it_once(self, tmp_path: Path) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)

        await asyncio.gather(env.ensure(), env.ensure(), env.ensure())

        assert len(runner.calls) == 2  # one venv + one install

    async def test_failed_setup_raises_and_is_retried_from_scratch(self, tmp_path: Path) -> None:
        env = _env(tmp_path, FakeRunner(fail_on="install"))
        with pytest.raises(PythonEnvSetupError, match="boom"):
            await env.ensure()

        retry_runner = FakeRunner()
        await _env(tmp_path, retry_runner).ensure()

        assert len(retry_runner.calls) == 2

    async def test_discards_a_half_built_environment(self, tmp_path: Path) -> None:
        (tmp_path / "env").mkdir()
        (tmp_path / "env" / "stale").write_text("x")

        await _env(tmp_path, FakeRunner()).ensure()

        assert not (tmp_path / "env" / "stale").exists()


class TestEnsureProgress:
    async def test_streams_the_output_of_each_step(self, tmp_path: Path) -> None:
        lines: list[str] = []

        await _env(tmp_path, FakeRunner()).ensure(on_output=lines.append)

        assert lines == ["output of venv", "output of pip"]

    async def test_is_ready_once_set_up(self, tmp_path: Path) -> None:
        env = _env(tmp_path, FakeRunner())
        assert not await env.is_ready()

        await env.ensure()

        assert await env.is_ready()
        assert await _env(tmp_path, FakeRunner()).is_ready()  # visible to a fresh instance too

    async def test_is_not_ready_after_a_failed_setup(self, tmp_path: Path) -> None:
        env = _env(tmp_path, FakeRunner(fail_on="install"))
        with pytest.raises(PythonEnvSetupError):
            await env.ensure()

        assert not await env.is_ready()


class TestRunCommand:
    async def test_streams_lines_and_returns_all_output(self) -> None:
        seen: list[str] = []
        code = "print('one'); print('two')"

        result = await run_command([sys.executable, "-c", code], {}, seen.append)

        assert seen == ["one", "two"]
        assert result == CommandResult(0, "one\ntwo\n")

    async def test_reports_a_failing_exit_code_and_stderr(self) -> None:
        code = "import sys; print('bad', file=sys.stderr); sys.exit(3)"

        result = await run_command([sys.executable, "-c", code], {})

        assert result.returncode == 3 and "bad" in result.output

    async def test_cancelling_kills_the_command(self) -> None:
        code = "import os, time; print(os.getpid(), flush=True); time.sleep(60)"
        started: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        task = asyncio.create_task(
            run_command([sys.executable, "-c", code], {}, started.set_result)
        )
        pid = int(await started)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        async with asyncio.timeout(5):
            while True:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                await asyncio.sleep(0.01)


class TestInstall:
    async def test_installs_trusted_requirements_into_the_environment(self, tmp_path: Path) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)
        await env.ensure()

        output = await env.install(["mlflow>=3"])

        argv = runner.argvs[-1]
        assert argv[:3] == [str(UV), "pip", "install"]
        assert argv[argv.index("--python") + 1] == str(env.python_executable)
        assert "--only-binary" in argv
        assert argv[-1] == "mlflow>=3"
        assert output == "ok"

    async def test_never_builds_the_environment_itself(self, tmp_path: Path) -> None:
        runner = FakeRunner()

        with pytest.raises(PythonEnvSetupError, match="not set up"):
            await _env(tmp_path, runner).install(["mlflow"])

        assert runner.calls == []

    async def test_rejects_untrusted_requirements_without_running_anything(
        self, tmp_path: Path
    ) -> None:
        runner = FakeRunner()

        with pytest.raises(UntrustedRequirementError):
            await _env(tmp_path, runner).install(["definitely-not-trusted"])
        with pytest.raises(UntrustedRequirementError, match="another"):
            await _env(tmp_path, runner).install(["foo", "another"], approved=["foo"])

        assert runner.calls == []

    async def test_installs_what_the_user_approved(self, tmp_path: Path) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)
        await env.ensure()
        assert env.untrusted_requirements(["mlflow", "foo>=1"]) == ["foo>=1"]
        await env.install(["mlflow", "foo>=1"], approved=["foo>=1"])
        assert runner.argvs[-1][-2:] == ["mlflow", "foo>=1"]

    async def test_resolves_exact_versions_without_installing(self, tmp_path: Path) -> None:
        await _env(tmp_path, FakeRunner()).ensure()
        argvs: list[list[str]] = []

        async def uv(argv: Sequence[str], env: Mapping[str, str], on_line: object) -> CommandResult:
            argvs.append(list(argv))
            return CommandResult(
                0, "Would install 2\n - wcwidth==0.1\n + Foo_Bar==1.2\n + wcwidth==0.2"
            )

        env = _env(tmp_path, uv)  # type: ignore[arg-type]
        assert await env.resolve(["foo-bar"]) == {"foo-bar": "1.2", "wcwidth": "0.2"}
        [argv] = argvs
        assert "--dry-run" in argv
        with pytest.raises(UntrustedRequirementError):
            await env.resolve(["-r secrets.txt"])

    async def test_keeps_the_preinstalled_packages_versions_unless_asked(
        self, tmp_path: Path
    ) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)
        await env.ensure()
        site_packages = env.python_executable.parent.parent / "lib/python3.12/site-packages"
        for name, version in (("pandas", "3.1.2"), ("polars", "2.2.0"), ("six", "1.0")):
            info = site_packages / f"{name}-{version}.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")
        await env.install(["mlflow", "Polars>=3"])
        # six only came along with others, so it may change.
        assert runner.argvs[-1][-3:] == ["mlflow", "Polars>=3", "pandas==3.1.2"]

    async def test_failure_raises_with_the_installer_output(self, tmp_path: Path) -> None:
        env = _env(tmp_path, FakeRunner())
        await env.ensure()
        with pytest.raises(PythonEnvSetupError, match="boom"):
            await _env(tmp_path, FakeRunner(fail_on="mlflow")).install(["mlflow"])

    async def test_installs_do_not_overlap(self, tmp_path: Path) -> None:
        in_flight = 0
        peak = 0

        async def run(
            argv: Sequence[str],
            env: Mapping[str, str],
            on_line: Callable[[str], None] | None = None,
        ) -> CommandResult:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            if argv[1] == "venv":
                Path(argv[-1]).mkdir(parents=True)
            return CommandResult(0, "ok")

        python_env = DesktopPythonEnv(
            tmp_path / "env",
            uv_bin=UV,
            requirements_file=LOCK,
            run=run,
            operating_system=OpenDataSciConfig().operating_system,
        )
        await python_env.ensure()
        await asyncio.gather(python_env.install(["mlflow"]), python_env.install(["optuna"]))

        assert peak == 1


class TestCommandPythonEnv:
    async def test_does_not_leak_host_secrets_to_the_installer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
        monkeypatch.setenv("PATH", "/usr/bin")
        monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
        monkeypatch.setenv("UV_INDEX_URL", "https://mirror.example/simple")
        runner = FakeRunner()

        await _env(tmp_path, runner).ensure()

        for _, env in runner.calls:
            assert "OPENAI_API_KEY" not in env and "AWS_SECRET_ACCESS_KEY" not in env
            assert env["PATH"] == "/usr/bin"
            assert env["HTTPS_PROXY"] == "http://proxy:3128"
            assert env["UV_INDEX_URL"] == "https://mirror.example/simple"


def test_python_executable_lives_inside_the_environment(tmp_path: Path) -> None:
    env = _env(tmp_path, FakeRunner())
    assert env.python_executable == tmp_path / "env" / "bin" / "python"


class TestCreateDesktopPythonEnv:
    def test_lives_outside_any_workspace_by_default(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        env = create_desktop_python_env(
            deep_learning=False, operating_system=OpenDataSciConfig().operating_system
        )

        assert (
            env.python_executable
            == tmp_path / ".opendatasci" / "pyenvs" / "default" / "bin" / "python"
        )

    def test_uses_the_bundled_uv(self, tmp_path: Path) -> None:
        env = create_desktop_python_env(
            deep_learning=False,
            root=tmp_path / "env",
            operating_system=OpenDataSciConfig().operating_system,
        )

        assert Path(env._uv) == Path(uv.find_uv_bin())

    def test_deep_learning_flag_selects_the_lock_file(self, tmp_path: Path) -> None:
        plain = create_desktop_python_env(
            deep_learning=False,
            root=tmp_path / "a",
            operating_system=OpenDataSciConfig().operating_system,
        )
        gpu = create_desktop_python_env(
            deep_learning=True,
            root=tmp_path / "b",
            operating_system=OpenDataSciConfig().operating_system,
        )

        assert plain._requirements_file == lock_file(deep_learning=False)
        assert gpu._requirements_file == lock_file(deep_learning=True)

    def test_deep_learning_frameworks_are_installable_only_with_the_extra(
        self, tmp_path: Path
    ) -> None:
        plain = create_desktop_python_env(
            deep_learning=False,
            root=tmp_path / "a",
            operating_system=OpenDataSciConfig().operating_system,
        )
        gpu = create_desktop_python_env(
            deep_learning=True,
            root=tmp_path / "b",
            operating_system=OpenDataSciConfig().operating_system,
        )

        assert "torch" not in plain._trusted
        assert "torch" in gpu._trusted


class TestInstalledPackages:
    def _install(self, root: Path, name: str, version: str = "1.0") -> None:
        dist_info = root / "lib" / "python3.12" / "site-packages" / f"{name}-{version}.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
        )

    async def test_reports_canonical_names_of_what_is_installed(self, tmp_path: Path) -> None:
        env = _env(tmp_path, FakeRunner())
        self._install(tmp_path / "env", "Sentence_Transformers")
        self._install(tmp_path / "env", "numpy")

        assert await env.installed_packages() == {"sentence-transformers", "numpy"}

    async def test_empty_before_the_environment_exists(self, tmp_path: Path) -> None:
        assert await _env(tmp_path, FakeRunner()).installed_packages() == frozenset()
