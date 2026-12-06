"""Unit tests for opendatasci.tools.python_env — the install_python_packages tool."""

from collections.abc import Sequence
from unittest.mock import AsyncMock, MagicMock

from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.python_env.requirements import UntrustedRequirementError
from opendatasci.tools.python_env import create_python_env_tools


def _python_env(install: AsyncMock) -> MagicMock:
    python_env = MagicMock(spec=BasePythonEnv)
    python_env.install = install
    return python_env


async def _invoke(python_env: BasePythonEnv, packages: Sequence[str]) -> str:
    (tool,) = create_python_env_tools(python_env)
    return await tool.ainvoke(
        {"packages": list(packages), "summary": "Installing mlflow", "communication": "c"}
    )


def test_exposes_a_single_install_tool() -> None:
    (tool,) = create_python_env_tools(_python_env(AsyncMock()))
    assert tool.name == "install_python_packages"


async def test_installs_the_requested_packages() -> None:
    install = AsyncMock(return_value="Installed mlflow")
    result = await _invoke(_python_env(install), ["mlflow>=3"])

    install.assert_awaited_once_with(["mlflow>=3"])
    assert "Installed mlflow" in result


async def test_reports_untrusted_packages_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=UntrustedRequirementError("Not allowed: 'evil'"))
    result = await _invoke(_python_env(install), ["evil"])

    assert "Not allowed: 'evil'" in result


async def test_reports_installer_failures_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=PythonEnvSetupError("Failed to install packages:\nboom"))
    result = await _invoke(_python_env(install), ["mlflow"])

    assert "boom" in result


def test_description_points_to_the_skill_for_what_is_allowed() -> None:
    (tool,) = create_python_env_tools(_python_env(AsyncMock()))
    assert "python-environment" in tool.description
