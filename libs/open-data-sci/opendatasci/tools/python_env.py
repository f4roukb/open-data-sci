"""Tool for extending the agent's desktop Python environment."""

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool, ToolException
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pydantic import BaseModel, PrivateAttr

from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.python_env.requirements import UntrustedRequirementError
from opendatasci.python_env.vulnerabilities import (
    Severity,
    serious_vulnerabilities,
    vulnerabilities_url,
)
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
        "skill says which packages are trusted: load it first. For any other, the user is asked "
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
    find_vulnerabilities: Callable[[str, str], Awaitable[Counter[Severity] | None]] = (
        serious_vulnerabilities
    )

    # What the user is being asked about, by request: the call starts over once they
    # answer, and must then install the very versions they were shown.
    _asked: dict[tuple[str, ...], tuple[list[str], str]] = PrivateAttr(default_factory=dict)

    @override
    async def _arun(
        self, packages: list[str], summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        try:
            untrusted = self.python_env.untrusted_requirements(packages)
            if not untrusted:
                return await self.python_env.install(packages) or "Installed."
            request = tuple(packages)
            if request not in self._asked:
                self._asked[request] = await self._versions_to_ask_about(packages, untrusted)
            exact, question = self._asked[request]
            if exact and not await self.approval_manager.ask_for_approval(
                action=f"Install {', '.join(exact)}", description=question
            ):
                del self._asked[request]
                return (
                    f"The user declined to install {', '.join(exact)}; nothing was installed. "
                    "Use what is installed or a trusted package, or ask the user how to go on."
                )
            del self._asked[request]
            to_install = [*(spec for spec in packages if spec not in untrusted), *exact]
            if not to_install:
                return "Already installed."
            return await self.python_env.install(to_install, approved=exact) or "Installed."
        except (UntrustedRequirementError, PythonEnvSetupError) as exc:
            raise ToolException(str(exc)) from exc

    async def _versions_to_ask_about(
        self, packages: list[str], untrusted: list[str]
    ) -> tuple[list[str], str]:
        """The *untrusted* ones among *packages* that aren't installed yet, at the exact
        versions that would be, and the question to the user."""
        versions = await self.python_env.resolve(packages)
        exact: list[str] = []
        lookups: list[tuple[str, str]] = []
        for requirement in map(Requirement, untrusted):
            if (version := versions.get(canonicalize_name(requirement.name))) is None:
                continue
            extras = f"[{','.join(sorted(requirement.extras))}]" if requirement.extras else ""
            exact.append(f"{requirement.name}{extras}=={version}")
            lookups.append((requirement.name, version))
        found = await asyncio.gather(*(self.find_vulnerabilities(*lookup) for lookup in lookups))
        return exact, _question(dict(zip(lookups, found, strict=True)))


def _question(found: dict[tuple[str, str], Counter[Severity] | None]) -> str:
    """Asks the user to approve packages (name, version), given the vulnerabilities *found*."""
    listed = ", ".join(f"{name} {version}" for name, version in found)
    sentences = [f"OpenDataSci wants to install {listed} from PyPI."]
    for (name, version), counts in found.items():
        this = "this version" if len(found) == 1 else f"{name} {version}"
        url = vulnerabilities_url(name, version)
        if counts is None:
            sentences.append(
                f"It couldn't confirm how many [critical or high CVEs]({url}) {this} has."
            )
        elif counts:
            totals = ", ".join(f"{counts[s]} {s}" for s in Severity if counts[s])
            subject = "This version" if len(found) == 1 else this
            sentences.append(f"{subject} has [known vulnerabilities]({url}) ({totals}).")
    return " ".join([*sentences, "Do you approve?"])


def create_python_env_tools(
    python_env: BasePythonEnv, approval_manager: BaseHumanApprovalManager
) -> list[BaseTool]:
    """Return the tools that install packages into *python_env*, asking the user
    through *approval_manager* about those that aren't trusted."""
    return [InstallFromPyPITool(python_env=python_env, approval_manager=approval_manager)]
