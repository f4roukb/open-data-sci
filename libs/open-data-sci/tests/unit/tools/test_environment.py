"""Unit tests for opendatasci.tools.environment — the install_python_packages tool."""

from collections.abc import Sequence
from unittest.mock import AsyncMock, MagicMock

from opendatasci.environment.base import BaseEnvironment, EnvironmentSetupError
from opendatasci.environment.requirements import UntrustedRequirementError
from opendatasci.tools.environment import create_environment_tools


def _environment(install: AsyncMock) -> MagicMock:
    environment = MagicMock(spec=BaseEnvironment)
    environment.install = install
    return environment


async def _invoke(environment: BaseEnvironment, packages: Sequence[str]) -> str:
    (tool,) = create_environment_tools(environment)
    return await tool.ainvoke(
        {"packages": list(packages), "summary": "Installing mlflow", "communication": "c"}
    )


def test_exposes_a_single_install_tool() -> None:
    (tool,) = create_environment_tools(_environment(AsyncMock()))
    assert tool.name == "install_python_packages"


async def test_installs_the_requested_packages() -> None:
    install = AsyncMock(return_value="Installed mlflow")
    result = await _invoke(_environment(install), ["mlflow>=3"])

    install.assert_awaited_once_with(["mlflow>=3"])
    assert "Installed mlflow" in result


async def test_reports_untrusted_packages_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=UntrustedRequirementError("Not allowed: 'evil'"))
    result = await _invoke(_environment(install), ["evil"])

    assert "Not allowed: 'evil'" in result


async def test_reports_installer_failures_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=EnvironmentSetupError("Failed to install packages:\nboom"))
    result = await _invoke(_environment(install), ["mlflow"])

    assert "boom" in result


def test_description_points_to_the_skill_for_what_is_allowed() -> None:
    (tool,) = create_environment_tools(_environment(AsyncMock()))
    assert "python-environment" in tool.description
