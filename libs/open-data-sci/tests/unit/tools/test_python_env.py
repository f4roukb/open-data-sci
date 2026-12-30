"""Unit tests for opendatasci.tools.python_env — the install_from_pypi tool."""

from collections.abc import Sequence
from unittest.mock import AsyncMock, MagicMock

from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.python_env.requirements import UntrustedRequirementError
from opendatasci.tools.python_env import create_python_env_tools


def _python_env(install: AsyncMock, untrusted: Sequence[str] = ()) -> MagicMock:
    python_env = MagicMock(spec=BasePythonEnv)
    python_env.untrusted_requirements.return_value = list(untrusted)
    python_env.install = install
    return python_env


def _user(approves: bool = True) -> MagicMock:
    user = MagicMock(spec=BaseHumanApprovalManager)
    user.ask_for_approval = AsyncMock(return_value=approves)
    return user


async def _invoke(
    python_env: BasePythonEnv, packages: Sequence[str], user: MagicMock | None = None
) -> str:
    (tool,) = create_python_env_tools(python_env, user or _user())
    return await tool.ainvoke(
        {"packages": list(packages), "summary": "Installing mlflow", "communication": "c"}
    )


def test_exposes_a_single_install_tool() -> None:
    (tool,) = create_python_env_tools(_python_env(AsyncMock()), _user())
    assert tool.name == "install_from_pypi"


async def test_installs_the_requested_packages() -> None:
    install = AsyncMock(return_value="Installed mlflow")
    user = _user()
    result = await _invoke(_python_env(install), ["mlflow>=3"], user)

    install.assert_awaited_once_with(["mlflow>=3"], approved=[])
    user.ask_for_approval.assert_not_awaited()
    assert "Installed mlflow" in result


async def test_asks_the_user_about_the_untrusted_ones_only() -> None:
    install = AsyncMock(return_value="ok")
    user = _user()
    await _invoke(_python_env(install, ["humanize>=4"]), ["mlflow", "humanize>=4"], user)

    asked = user.ask_for_approval.await_args.kwargs
    assert asked["action"] == "Install from PyPI: humanize>=4"
    assert "outside the sandbox" in asked["heads_up"]
    install.assert_awaited_once_with(["mlflow", "humanize>=4"], approved=["humanize>=4"])


async def test_nothing_is_installed_when_the_user_declines() -> None:
    install = AsyncMock()
    result = await _invoke(_python_env(install, ["humanize"]), ["mlflow", "humanize"], _user(False))

    assert "declined to install humanize" in result
    install.assert_not_awaited()


async def test_reports_untrusted_packages_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=UntrustedRequirementError("Not allowed: 'evil'"))
    result = await _invoke(_python_env(install), ["evil"])

    assert "Not allowed: 'evil'" in result


async def test_reports_installer_failures_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=PythonEnvSetupError("Failed to install packages:\nboom"))
    result = await _invoke(_python_env(install), ["mlflow"])

    assert "boom" in result


def test_description_points_to_the_skill_for_what_is_allowed() -> None:
    (tool,) = create_python_env_tools(_python_env(AsyncMock()), _user())
    assert "python-environment" in tool.description
