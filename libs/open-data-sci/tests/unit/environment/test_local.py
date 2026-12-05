"""Unit tests for opendatasci.environment.local.LocalEnvironment (uv is never run)."""

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
import uv

from opendatasci.environment.base import EnvironmentSetupError
from opendatasci.environment.local import (
    CommandResult,
    LocalEnvironment,
    create_local_environment,
)
from opendatasci.environment.requirements import (
    BASE_REQUIREMENTS,
    DEEP_LEARNING_REQUIREMENTS,
    UntrustedRequirementError,
    default_base_requirements,
)

UV = Path("/fake/uv")


class FakeRunner:
    """Records every command; fails the ones whose argv contains a ``fail_on`` token."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.calls: list[tuple[list[str], dict[str, str]]] = []
        self._fail_on = fail_on

    async def __call__(self, argv: Sequence[str], env: Mapping[str, str]) -> CommandResult:
        await asyncio.sleep(0)  # yield, so concurrent callers can interleave
        self.calls.append((list(argv), dict(env)))
        if argv[1] == "venv":  # what the real `uv venv` does
            Path(argv[-1]).mkdir(parents=True)
        if self._fail_on and self._fail_on in argv:
            return CommandResult(returncode=1, output="boom")
        return CommandResult(returncode=0, output="ok")

    @property
    def argvs(self) -> list[list[str]]:
        return [argv for argv, _ in self.calls]


def _env(tmp_path: Path, runner: FakeRunner, **kwargs: object) -> LocalEnvironment:
    return LocalEnvironment(
        tmp_path / "env",
        uv_bin=UV,
        base_requirements=["numpy", "pandas"],
        python="/usr/bin/python3",
        run=runner,
        **kwargs,  # type: ignore[arg-type]
    )


class TestEnsure:
    async def test_creates_venv_then_installs_base_requirements(self, tmp_path: Path) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)

        await env.ensure()

        venv_cmd, install_cmd = runner.argvs
        assert venv_cmd == [str(UV), "venv", "--python", "/usr/bin/python3", str(tmp_path / "env")]
        assert install_cmd[:4] == [str(UV), "pip", "install", "--python"]
        assert install_cmd[4] == str(env.python_executable)
        assert "--only-binary" in install_cmd and ":all:" in install_cmd
        assert install_cmd[-2:] == ["numpy", "pandas"]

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
        with pytest.raises(EnvironmentSetupError, match="boom"):
            await env.ensure()

        retry_runner = FakeRunner()
        await _env(tmp_path, retry_runner).ensure()

        assert len(retry_runner.calls) == 2

    async def test_discards_a_half_built_environment(self, tmp_path: Path) -> None:
        (tmp_path / "env").mkdir()
        (tmp_path / "env" / "stale").write_text("x")

        await _env(tmp_path, FakeRunner()).ensure()

        assert not (tmp_path / "env" / "stale").exists()


class TestInstall:
    async def test_installs_trusted_requirements_into_the_environment(self, tmp_path: Path) -> None:
        runner = FakeRunner()
        env = _env(tmp_path, runner)

        output = await env.install(["mlflow>=3"])

        argv = runner.argvs[-1]
        assert argv[:3] == [str(UV), "pip", "install"]
        assert argv[argv.index("--python") + 1] == str(env.python_executable)
        assert "--only-binary" in argv
        assert argv[-1] == "mlflow>=3"
        assert output == "ok"

    async def test_sets_the_environment_up_first(self, tmp_path: Path) -> None:
        runner = FakeRunner()

        await _env(tmp_path, runner).install(["mlflow"])

        assert [argv[1] for argv in runner.argvs] == ["venv", "pip", "pip"]

    async def test_rejects_untrusted_requirements_without_running_anything(
        self, tmp_path: Path
    ) -> None:
        runner = FakeRunner()

        with pytest.raises(UntrustedRequirementError):
            await _env(tmp_path, runner).install(["definitely-not-trusted"])

        assert runner.calls == []

    async def test_failure_raises_with_the_installer_output(self, tmp_path: Path) -> None:
        env = _env(tmp_path, FakeRunner())
        await env.ensure()
        with pytest.raises(EnvironmentSetupError, match="boom"):
            await _env(tmp_path, FakeRunner(fail_on="mlflow")).install(["mlflow"])

    async def test_installs_do_not_overlap(self, tmp_path: Path) -> None:
        in_flight = 0
        peak = 0

        async def run(argv: Sequence[str], env: Mapping[str, str]) -> CommandResult:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            if argv[1] == "venv":
                Path(argv[-1]).mkdir(parents=True)
            return CommandResult(0, "ok")

        environment = LocalEnvironment(
            tmp_path / "env", uv_bin=UV, base_requirements=["numpy"], run=run
        )
        await asyncio.gather(environment.install(["mlflow"]), environment.install(["optuna"]))

        assert peak == 1


class TestCommandEnvironment:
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


class TestDefaultBaseRequirements:
    def test_core_stack_only_by_default(self) -> None:
        assert default_base_requirements(deep_learning=False) == list(BASE_REQUIREMENTS)

    def test_deep_learning_adds_the_framework_stack(self) -> None:
        assert default_base_requirements(deep_learning=True) == [
            *BASE_REQUIREMENTS,
            *DEEP_LEARNING_REQUIREMENTS,
        ]


class TestCreateLocalEnvironment:
    def test_lives_outside_any_workspace_by_default(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(Path, "home", lambda: tmp_path)

        env = create_local_environment(deep_learning=False)

        assert (
            env.python_executable
            == tmp_path / ".opendatasci" / "envs" / "default" / "bin" / "python"
        )

    def test_uses_the_bundled_uv(self, tmp_path: Path) -> None:
        env = create_local_environment(deep_learning=False, root=tmp_path / "env")

        assert Path(env._uv) == Path(uv.find_uv_bin())

    def test_deep_learning_flag_selects_the_base_packages(self, tmp_path: Path) -> None:
        plain = create_local_environment(deep_learning=False, root=tmp_path / "a")
        gpu = create_local_environment(deep_learning=True, root=tmp_path / "b")

        assert "torch" not in plain._base_requirements
        assert "torch" in gpu._base_requirements

    def test_deep_learning_frameworks_are_installable_only_with_the_extra(
        self, tmp_path: Path
    ) -> None:
        plain = create_local_environment(deep_learning=False, root=tmp_path / "a")
        gpu = create_local_environment(deep_learning=True, root=tmp_path / "b")

        assert "torch" not in plain._trusted
        assert "torch" in gpu._trusted
