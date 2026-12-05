"""Tool for extending the agent's local Python environment."""

from typing import Any, override

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from opendatasci.environment.base import BaseEnvironment, EnvironmentSetupError
from opendatasci.environment.requirements import UntrustedRequirementError
from opendatasci.tools.base import OpenDataSciBaseTool


class InstallPythonPackagesTool(OpenDataSciBaseTool):
    """Install trusted packages into the environment ``execute_python_code`` runs in."""

    class CallArgs(BaseModel):
        packages: list[str]
        summary: str
        communication: str

    name: str = "install_python_packages"
    description: str = (
        "Install Python packages into the environment that execute_python_code runs in.\n\n"
        "Code execution itself has no network access, so install what the task needs "
        "before importing it. Use one shared environment for the whole task rather than "
        "installing the same packages repeatedly. Requirements are plain PyPI names with "
        'optional extras and version specifiers (e.g. "mlflow>=3"); only trusted packages '
        "are allowed, listed in the python-environment skill. Load that skill first.\n\n"
        "Args:\n"
        "    packages:      Requirements to install.\n"
        '    summary:       3-4 word status label (e.g. "Installing mlflow").\n'
        "    communication: Brief message to the user about what you're doing."
    )
    args_schema: type[BaseModel] = CallArgs

    environment: BaseEnvironment

    @override
    async def _arun(
        self, packages: list[str], summary: str, communication: str, **kwargs: Any
    ) -> str:
        try:
            return await self.environment.install(packages) or "Installed."
        except (UntrustedRequirementError, EnvironmentSetupError) as exc:
            return str(exc)


def create_environment_tools(environment: BaseEnvironment) -> list[BaseTool]:
    """Return the tools that extend *environment* with packages."""
    return [InstallPythonPackagesTool(environment=environment)]
