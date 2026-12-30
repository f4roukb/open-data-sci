"""Execution tools: running commands and listing Python libraries."""

import json
import re
from typing import Any, ClassVar, override
from uuid import UUID

from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, model_validator

from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.sandbox.base import BaseStatelessSandbox, SandboxExecResult
from opendatasci.tasks.base import BaseBackgroundTaskManager, RunMode
from opendatasci.tools.base import OpenDataSciBaseTool

# A host name with at least one dot, or *. and one: what the sandbox's
# allowlist matches. No scheme, path, port or bare TLD.
_DOMAIN = re.compile(r"^(\*\.)?[a-z0-9-]+(\.[a-z0-9-]+)+$")


def _format_cli_result(result: SandboxExecResult, blocked_hint: str = "") -> str:
    """Format a command's SandboxExecResult as a string for the agent, with
    *blocked_hint* (``{domains}`` in it filled in) when hosts were blocked."""
    if result.success:
        text = result.stdout or "Command succeeded (no output)."
    else:
        parts = []
        if result.stdout:
            parts.append(f"stdout:\n{result.stdout}")
        if result.error:
            parts.append(result.error)
        text = "\n".join(parts) if parts else "Command failed."
    if result.blocked_domains and blocked_hint:
        listed = ", ".join(result.blocked_domains)
        quoted = ", ".join(json.dumps(d) for d in result.blocked_domains)
        text += f"\n\nBlocked: {listed} (not allowed). " + blocked_hint.format(domains=quoted)
    return text


class ListPythonPackagesTool(OpenDataSciBaseTool):
    """List the Python libraries the sandbox provides."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "list_python_packages"
    name: str = TOOL_NAME
    description: str = (
        "List the libraries of the Python environment execute runs, with versions.\n\n"
        "The sandbox's libraries are fixed and cannot be installed or changed, so check "
        "this before writing code that imports a non-standard library. Stdlib modules "
        "are always present.\n\n"
        "Args:\n"
        '    summary:       3-4 word status label (e.g. "Checking libraries").\n'
        "    communication: Optional update to the user that follows on from your previous ones:\n"
        "                   what you've found and what you're doing next. The user sees only\n"
        "                   these updates and your final answer, so keep them informed as you go,\n"
        "                   but leave it out when there's nothing new to say."
    )
    args_schema: type[BaseModel] = CallArgs

    sandbox: BaseStatelessSandbox

    @override
    async def _arun(self, **kwargs: Any) -> str:
        try:
            packages = await self.sandbox.list_packages()
        except RuntimeError as exc:
            raise ToolException(f"Could not list the available libraries: {exc}") from exc
        return ", ".join(packages) or "No third-party libraries are installed."


def _execute_description(
    platform: str, extra: str = "", extra_args: str = "", network: str = ""
) -> str:
    """The ``execute`` tool's description, for a sandbox running on *platform*."""
    return f"""\
Run a shell command in the workspace directory, on {platform}.

Python runs through it too: ``python3`` is the workspace's Python environment.
Use ``python3 -c '...'`` for a short snippet, or write a script into the workspace
and run ``python3 script.py`` for anything longer. Each command is a fresh
process: only files persist between runs, so save outputs worth keeping under
``opendatasci/artifacts/``. ``.opendatasci/`` is read-only.
{network}
# How NOT to use this tool
- Don't retry a failing command verbatim; address the error first.
- Don't use it when ``list_workspace_files`` or ``grep`` already covers the need.
{extra}
Args:
    command:          Shell command (e.g. ``"grep -r 'keyword' ."``, ``"python3 analysis.py"``).
    summary:          3-4 word status label (e.g. "Calculating monthly totals").
    communication:    Optional update to the user that follows on from your previous ones:
                      what you've found and what you're doing next. The user sees only
                      these updates and your final answer, so keep them informed as you go,
                      but leave it out when there's nothing new to say
                      (e.g. "The sales data loads cleanly; now let me check for missing values.").{extra_args}"""


class ExecuteForegroundOnlyTool(OpenDataSciBaseTool):
    """Run a shell command in the sandbox and wait for the result.

    For worker agents, which can neither monitor background runs nor ask the
    user for approval; the main agent gets :class:`ExecuteTool`.
    """

    class CallArgs(BaseModel):
        command: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "execute"
    name: str = TOOL_NAME
    description: str = ""  # Names the sandbox's platform: set by _describe.
    args_schema: type[BaseModel] = CallArgs

    sandbox: BaseStatelessSandbox

    _BLOCKED_HINT: ClassVar[str] = (
        "You can't get access yourself: if you need it, say so in your answer, with the domains."
    )
    _NETWORK: ClassVar[str] = """
Code reaches only the domains the user allows (common data hosts such as GitHub
and Hugging Face by default); a request to any other fails, and the result
names its host. Packages install with ``install_from_pypi``, not ``pip``.
"""

    @model_validator(mode="after")
    def _describe(self) -> "ExecuteForegroundOnlyTool":
        self.description = _execute_description(
            self.sandbox.platform,
            network=self._NETWORK if self.sandbox.controls_network else "",
        )
        return self

    @override
    async def _arun(
        self, command: str, summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        return await self._run_foreground(command)

    async def _run_foreground(self, command: str) -> str:
        result = await self.sandbox.execute_command(command)
        text = _format_cli_result(result, self._BLOCKED_HINT)
        if not result.success:
            raise ToolException(text)
        return text


class ExecuteTool(ExecuteForegroundOnlyTool):
    """Run a shell command in the sandbox, in the background if asked, and
    after the user's approval if asked."""

    class CallArgs(ExecuteForegroundOnlyTool.CallArgs):
        run_mode: RunMode = RunMode.FOREGROUND
        request_approval: bool = False
        network_domains: list[str] = []
        serve_port: int | None = None

    _COMMAND_DECLINED_MESSAGE: ClassVar[str] = (
        "The user declined to run this command. If the command had a potential security "
        "risk, maybe you need to try a safer approach that the user may be more inclined "
        "to accept. Never attempt to execute harmful commands."
    )

    _BLOCKED_HINT: ClassVar[str] = (
        "If the command needs them, rerun it with network_domains=[{domains}] to ask the user."
    )
    _NETWORK: ClassVar[str] = """
Code reaches only the domains the user allows (common data hosts such as GitHub
and Hugging Face by default); a request to any other fails, and the result
names its host. To reach another site, list its domains in ``network_domains``:
the user is asked once, and if they agree every later command may reach them
for the rest of the session. Ask only for what the task needs: code that can
reach a site can also send it data. Packages install with
``install_from_pypi``, not ``pip``.
"""
    _SERVE: ClassVar[str] = """
# Showing the user a server
To let the user open an app or server you start (Streamlit, Dash, Jupyter, a
web page, an API), pass the port it listens on as ``serve_port``. It runs in
the background and the user opens ``http://127.0.0.1:<serve_port>``; stop it
with ``stop_task``. Have it listen on that port (e.g.
``streamlit run app.py --server.port 8501 --server.headless true``).
Don't test it with ``curl`` or the like: your other commands run on a network of
their own, so they are refused even when it works. It is up if its task is still
running a few seconds later (``check_task``).
"""

    args_schema: type[BaseModel] = CallArgs

    background_task_manager: BaseBackgroundTaskManager
    approval_manager: BaseHumanApprovalManager

    @model_validator(mode="after")
    def _describe(self) -> "ExecuteTool":
        network_args = (
            """
    network_domains:  Domains the command needs beyond those allowed (e.g.
                      ``["data.gov", "*.kaggle.com"]``; ``*.`` for subdomains).
                      The user is asked before it runs."""
            if self.sandbox.controls_network
            else ""
        )
        serve_args = (
            """
    serve_port:       Port (1024-65535) of a server the command starts, for the
                      user to open; runs in the background."""
            if self.sandbox.can_expose_ports
            else ""
        )
        self.description = _execute_description(
            self.sandbox.platform,
            network=self._NETWORK if self.sandbox.controls_network else "",
            extra="""
# Background runs
Set ``run_mode="background"`` for long work you don't need right away (training,
large-scale processing): it returns a task ID immediately. Each line the command
prints goes to the task's activity log, so print progress and register a
`monitor_task` for a marker you expect ("epoch 5 done", "ERROR") rather than
polling; `check_task`/`list_tasks` inspect the run and `stop_task` stops it.
Keep quick commands, and anything you need before going on, in the foreground.
"""
            + (self._SERVE if self.sandbox.can_expose_ports else ""),
            extra_args="""
    run_mode:         "foreground" (default) waits for the result; "background"
                      returns a task ID immediately.
    request_approval: True when the command could disrupt the user's device or
                      active work in any way: it then runs only once the user
                      approves. Leave False for trivially safe read-only work."""
            + network_args
            + serve_args,
        )
        return self

    async def _allow_network(self, domains: list[str], summary: str) -> str | None:
        """Get *domains* allowed, asking the user for those that aren't yet.
        ``None`` once they are; otherwise why not, for the agent."""
        if not self.sandbox.controls_network:
            return "This sandbox can't open network access per domain; leave network_domains out."
        domains = [d.strip().lower() for d in domains]
        if invalid := [d for d in domains if not _DOMAIN.match(d)]:
            return (
                f"{', '.join(map(repr, invalid))}: not a domain. Give host names only, "
                'like "data.gov" or "*.kaggle.com", without scheme, path or port.'
            )
        new = list(dict.fromkeys(self.sandbox.disallowed_domains(domains)))
        if not new:
            return None
        listed = ", ".join(new)
        if not await self.approval_manager.ask_for_approval(
            action=f"Allow network access to: {listed}",
            description=(
                f"The agent's code could reach {listed} for the rest of this session "
                f"(task: {summary})."
            ),
            heads_up=(
                "Code that can reach a site can also send data to it, including "
                "from your workspace."
            ),
        ):
            return (
                f"The user declined network access to {listed}; the command didn't run. "
                "Find another way, or ask the user how they'd like to get the data."
            )
        await self.sandbox.allow_domains(new)
        return None

    @override
    async def _arun(
        self,
        command: str,
        summary: str,
        communication: str | None = None,
        run_mode: RunMode = RunMode.FOREGROUND,
        request_approval: bool = False,
        network_domains: list[str] | None = None,
        serve_port: int | None = None,
        **kwargs: Any,
    ) -> str:
        if serve_port is not None:
            if not self.sandbox.can_expose_ports:
                return "This sandbox can't show servers to the user; leave serve_port out."
            if not 1024 <= serve_port <= 65535:
                return "serve_port must be between 1024 and 65535."
            run_mode = RunMode.BACKGROUND  # a server runs until stopped
        if network_domains and (refusal := await self._allow_network(network_domains, summary)):
            return refusal
        if request_approval and not await self.approval_manager.ask_for_command_approval(command):
            return self._COMMAND_DECLINED_MESSAGE

        if run_mode == RunMode.FOREGROUND:
            return await self._run_foreground(command)

        async def _work(task_id: UUID) -> str:
            async def _on_stdout_line(line: str) -> None:
                await self.background_task_manager.push_activity(task_id, line)

            result = await self.sandbox.execute_command(
                command, on_stdout_line=_on_stdout_line, expose_port=serve_port
            )
            return _format_cli_result(result, self._BLOCKED_HINT)

        task_id = await self.background_task_manager.submit_task(_work, summary=summary)
        served = (
            f"The user can open it at http://127.0.0.1:{serve_port} once it is up; "
            "tell them. If the task is still running in a few seconds, it is up. Don't test it "
            "with your other commands: they can't reach it, even when it works.\n"
            if serve_port is not None
            else ""
        )
        return (
            f"Scheduled background task_id={task_id} — {summary}\n{served}"
            "Use `check_task`/`list_tasks` to monitor, `stop_task` to stop it, "
            "or `monitor_task` to watch its activity log for a pattern."
        )


def create_coding_tools(
    sandbox: BaseStatelessSandbox,
    *,
    background_task_manager: BaseBackgroundTaskManager | None = None,
    approval_manager: BaseHumanApprovalManager | None = None,
    list_packages: bool = False,
) -> list[BaseTool]:
    """Return the ``execute`` tool bound to *sandbox*, plus ``list_python_packages``
    when *list_packages* is set.

    *list_packages* is for sandboxes whose libraries are fixed (cloud mode);
    where the agent manages its own environment it checks for itself.

    The main agent passes both *background_task_manager* and *approval_manager*
    and gets ``run_mode`` and ``request_approval`` arguments. Workers pass
    neither: they can't monitor background runs (no ``check_task``), nor pause
    for approval (no checkpointed graph).
    """
    if background_task_manager is None and approval_manager is None:
        execute: BaseTool = ExecuteForegroundOnlyTool(sandbox=sandbox)
    else:
        execute = ExecuteTool(
            sandbox=sandbox,
            background_task_manager=background_task_manager,
            approval_manager=approval_manager,
        )
    return [execute, *([ListPythonPackagesTool(sandbox=sandbox)] if list_packages else [])]
