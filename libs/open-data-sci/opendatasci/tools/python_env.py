"""Tool for extending the agent's desktop Python environment."""

from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.python_env.requirements import UntrustedRequirementError
from opendatasci.tools.base import OpenDataSciBaseTool


class InstallFromPyPITool(OpenDataSciBaseTool):
    """Install packages into the environment ``execute`` runs in, asking the user
    about those that aren't trusted."""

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
        'optional extras and version specifiers (e.g. "mlflow>=3"). The python-environment '
        "skill lists the trusted packages: load it first. For any other, the user is asked "
        "to approve the installation, so prefer a trusted package that does the job, and "
        "check the name: a misspelt one may be someone else's package.\n\n"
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
    approval_manager: BaseHumanApprovalManager

    @override
    async def _arun(
        self, packages: list[str], summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        try:
            untrusted = self.python_env.untrusted_requirements(packages)
            if untrusted and not await self._ask_to_install(untrusted, summary):
                return (
                    f"The user declined to install {', '.join(untrusted)}; nothing was installed. "
                    "Use what is installed or a trusted package, or ask the user how to go on."
                )
            return await self.python_env.install(packages, approved=untrusted) or "Installed."
        except (UntrustedRequirementError, PythonEnvSetupError) as exc:
            return str(exc)

    async def _ask_to_install(self, untrusted: list[str], summary: str) -> bool:
        listed = ", ".join(untrusted)
        return await self.approval_manager.ask_for_approval(
            action=f"Install from PyPI: {listed}",
            description=(
                f"The agent wants to add {listed} to its Python environment, which all your "
                f"workspaces share (task: {summary})."
            ),
            heads_up=(
                "OpenDataSci doesn't know this package, and anyone can publish on PyPI: check "
                "the name. The code of installed packages can also run outside the sandbox, "
                "when the agent queries your databases."
            ),
        )


def create_python_env_tools(
    python_env: BasePythonEnv, approval_manager: BaseHumanApprovalManager
) -> list[BaseTool]:
    """Return the tools that install packages into *python_env*, asking the user
    through *approval_manager* about those that aren't trusted."""
    return [InstallFromPyPITool(python_env=python_env, approval_manager=approval_manager)]
