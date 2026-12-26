"""Tool for extending the agent's desktop Python environment."""

from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.python_env.requirements import UntrustedRequirementError
from opendatasci.tools.base import OpenDataSciBaseTool


class InstallFromPyPITool(OpenDataSciBaseTool):
    """Install trusted packages into the environment ``execute`` runs in."""

    class CallArgs(BaseModel):
        packages: list[str]
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "install_from_pypi"
    name: str = TOOL_NAME
    description: str = (
        "Install Python packages into the environment that execute runs in.\n\n"
        "Code can't install packages itself (it can't reach PyPI), so install what the "
        "task needs before importing it. Use one shared environment for the whole task rather than "
        "installing the same packages repeatedly. Requirements are plain PyPI names with "
        'optional extras and version specifiers (e.g. "mlflow>=3"); only trusted packages '
        "are allowed, listed in the python-environment skill. Load that skill first.\n\n"
        "Args:\n"
        "    packages:      Requirements to install.\n"
        '    summary:       3-4 word status label (e.g. "Installing mlflow").\n'
        "    communication: Optional update to the user that follows on from your previous ones:\n"
        "                   what you've found and what you're doing next. The user sees only\n"
        "                   these updates and your final answer, so keep them informed as you go,\n"
        "                   but leave it out when there's nothing new to say."
    )
    args_schema: type[BaseModel] = CallArgs

    python_env: BasePythonEnv

    @override
    async def _arun(
        self, packages: list[str], summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        try:
            return await self.python_env.install(packages) or "Installed."
        except (UntrustedRequirementError, PythonEnvSetupError) as exc:
            return str(exc)


def create_python_env_tools(python_env: BasePythonEnv) -> list[BaseTool]:
    """Return the tools that install packages into *python_env*."""
    return [InstallFromPyPITool(python_env=python_env)]
