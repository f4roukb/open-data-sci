"""Execution tools: running commands, listing Python libraries, reviewing code."""

import ast
from typing import Any, ClassVar, Literal, override
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr, model_validator

from opendatasci.configs import OpenDataSciConfig
from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.models.factory import bind_structured_output, create_model
from opendatasci.sandbox.base import BaseSandbox, SandboxExecResult
from opendatasci.tasks.base import BackgroundTaskManagerBase, RunMode
from opendatasci.tools.base import OpenDataSciBaseTool


def _format_cli_result(result: SandboxExecResult) -> str:
    """Format a command's SandboxExecResult as a string for the agent."""
    if result.success:
        return result.stdout or "Command succeeded (no output)."
    parts = []
    if result.stdout:
        parts.append(f"stdout:\n{result.stdout}")
    if result.error:
        parts.append(result.error)
    return "\n".join(parts) if parts else "Command failed."


class ListPythonLibsTool(OpenDataSciBaseTool):
    """List the Python libraries the sandbox provides."""

    class CallArgs(BaseModel):
        summary: str
        communication: str

    TOOL_NAME: ClassVar[str] = "list_python_libs"
    name: str = TOOL_NAME
    description: str = (
        "List the libraries of the Python environment execute runs, with versions.\n\n"
        "The sandbox's libraries are fixed and cannot be installed or changed, so check "
        "this before writing code that imports a non-standard library. Stdlib modules "
        "are always present."
    )
    args_schema: type[BaseModel] = CallArgs

    sandbox: BaseSandbox

    @override
    async def _arun(self, **kwargs: Any) -> str:
        try:
            packages = await self.sandbox.list_packages()
        except RuntimeError as exc:
            return f"Could not list the available libraries: {exc}"
        return ", ".join(packages) or "No third-party libraries are installed."


def _execute_description(platform: str, extra: str = "", extra_args: str = "") -> str:
    """The ``execute`` tool's description, for a sandbox running on *platform*."""
    return f"""\
Run a shell command in the workspace directory, on {platform}.

Python runs through it too: ``python3`` is the workspace's Python environment.
Use ``python3 -c '...'`` for a short snippet, or write a script into the workspace
and run ``python3 script.py`` for anything longer. Each command is a fresh
process: only files persist between runs, so save outputs worth keeping under
``artifacts/``. ``.opendatasci/`` is read-only.

The network is closed except for GitHub's hosts, for read-only ``gh`` lookups
(see the ``github-com`` skill).

# How NOT to use this tool
- Don't retry a failing command verbatim; address the error first.
- Don't use it when ``list_workspace_files`` already covers the need.
{extra}
Args:
    command:          Shell command (e.g. ``"grep -r 'keyword' ."``, ``"python3 analysis.py"``).
    summary:          3-4 word status label (e.g. "Calculating monthly totals").
    communication:    Brief message to the user about what you're doing
                      (e.g. "Let me load the sales data and check for missing values.").{extra_args}"""


class ExecuteForegroundOnlyTool(OpenDataSciBaseTool):
    """Run a shell command in the sandbox and wait for the result.

    For worker agents, which can neither monitor background runs nor ask the
    user for approval; the main agent gets :class:`ExecuteTool`.
    """

    class CallArgs(BaseModel):
        command: str
        summary: str
        communication: str

    TOOL_NAME: ClassVar[str] = "execute"
    name: str = TOOL_NAME
    description: str = ""  # Names the sandbox's platform: set by _describe.
    args_schema: type[BaseModel] = CallArgs

    sandbox: BaseSandbox

    @model_validator(mode="after")
    def _describe(self) -> "ExecuteForegroundOnlyTool":
        self.description = _execute_description(self.sandbox.platform)
        return self

    @override
    async def _arun(self, command: str, summary: str, communication: str, **kwargs: Any) -> str:
        return _format_cli_result(await self.sandbox.execute_cli(command))


class ExecuteTool(ExecuteForegroundOnlyTool):
    """Run a shell command in the sandbox, in the background if asked, and
    after the user's approval if asked."""

    class CallArgs(ExecuteForegroundOnlyTool.CallArgs):
        run_mode: RunMode = RunMode.FOREGROUND
        request_approval: bool = False

    _COMMAND_DECLINED_MESSAGE: ClassVar[str] = (
        "The user declined to run this command. If the command had a potential security "
        "risk, maybe you need to try a safer approach that the user may be more inclined "
        "to accept. Never attempt to execute harmful commands."
    )

    args_schema: type[BaseModel] = CallArgs

    background_task_manager: BackgroundTaskManagerBase
    approval_manager: HumanApprovalBaseManager

    @model_validator(mode="after")
    def _describe(self) -> "ExecuteTool":
        self.description = _execute_description(
            self.sandbox.platform,
            extra="""
# Background runs
Set ``run_mode="background"`` for long work you don't need right away (training,
large-scale processing): it returns a task ID immediately. Each line the command
prints goes to the task's activity log, so print progress and register a
`monitor_task` for a marker you expect ("epoch 5 done", "ERROR") rather than
polling; `check_task`/`list_tasks` inspect the run and `stop_task` stops it.
Keep quick commands, and anything you need before going on, in the foreground.
""",
            extra_args="""
    run_mode:         "foreground" (default) waits for the result; "background"
                      returns a task ID immediately.
    request_approval: True when the command could disrupt the user's device or
                      active work in any way: it then runs only once the user
                      approves. Leave False for trivially safe read-only work.""",
        )
        return self

    @override
    async def _arun(
        self,
        command: str,
        summary: str,
        communication: str,
        run_mode: RunMode = RunMode.FOREGROUND,
        request_approval: bool = False,
        **kwargs: Any,
    ) -> str:
        if request_approval and not await self.approval_manager.ask_for_command_approval(command):
            return self._COMMAND_DECLINED_MESSAGE

        if run_mode == RunMode.FOREGROUND:
            return _format_cli_result(await self.sandbox.execute_cli(command))

        async def _work(task_id: UUID) -> str:
            async def _on_stdout_line(line: str) -> None:
                await self.background_task_manager.push_activity(task_id, line)

            result = await self.sandbox.execute_cli(command, on_stdout_line=_on_stdout_line)
            return _format_cli_result(result)

        task_id = await self.background_task_manager.submit_task(_work, summary=summary)
        return (
            f"Scheduled background task_id={task_id} — {summary}\n"
            "Use `check_task`/`list_tasks` to monitor, `stop_task` to stop it, "
            "or `monitor_task` to watch its activity log for a pattern."
        )


class VerifyPythonCodeTool(OpenDataSciBaseTool):
    """Gate-check Python code for correctness and optimality."""

    class CallArgs(BaseModel):
        code: str
        context: str = ""
        summary: str
        communication: str

    class _CodeReview(BaseModel):
        verdict: Literal["LGTM", "NEEDS CHANGES"] = Field(
            description="Overall verdict: LGTM if the code is correct and optimal, NEEDS CHANGES otherwise."
        )
        correctness: str = Field(
            description=(
                "Concise findings on correctness: bugs, logical errors, off-by-one errors, "
                "incorrect API usage, unhandled edge cases, type mismatches. "
                'Use "No issues found." if none.'
            )
        )
        optimality: str = Field(
            description=(
                "Concise findings on optimality: unnecessary latency, excessive memory allocation, "
                "redundant computation, missed vectorisation, suboptimal data structures. "
                'Use "No issues found." if none.'
            )
        )

    _REVIEW_SYSTEM_PROMPT: ClassVar[str] = """\
You are an expert Python code reviewer. Your role is to critically evaluate code \
before it runs in an expensive or high-latency pipeline stage, where a bug or \
inefficiency could be very costly to recover from.

Review the provided code on exactly two dimensions:

**Correctness** — bugs, logical errors, off-by-one errors, incorrect API usage, \
unhandled edge cases, wrong variable names, type mismatches, or any issue that would \
cause the code to raise an exception or produce incorrect results at runtime.

**Optimality** — unnecessary latency (e.g. redundant passes over large datasets, \
serial loops that should be vectorised, blocking I/O inside loops), excessive memory \
allocation, redundant computation, or suboptimal algorithm/data-structure choices \
that inflate wall-clock time or peak memory usage.

Be terse. Reference specific lines or variable names. Do not explain what the code does.\
"""

    TOOL_NAME: ClassVar[str] = "verify_python_code"
    name: str = TOOL_NAME
    description: str = """\
Gate-check Python code for correctness and optimality before a costly execution.

Returns a LGTM / NEEDS CHANGES verdict with per-dimension findings.

# When to use this tool
- Before executing code whose failure mid-pipeline would be expensive to recover from:
  model training, distributed jobs, multi-step preprocessing pipelines.
- When the code is non-trivial and bugs would be hard to diagnose post-hoc.

# When NOT to use this tool
- When the code is cheap to run — just execute it and fix errors from the output.
- As a substitute for running code: verification reduces obvious risk but does not
  prove correctness.

Args:
    code:          Python code to review.
    context:       Optional description of what the code does and any relevant
                   constraints (e.g. "Trains a gradient-boosting classifier on a
                   10 M-row DataFrame; must finish in under 30 s and use < 8 GB RAM").
    summary:       3-4 word status label (e.g. "Reviewing pipeline code").
    communication: Brief message to the user about what you're doing
                   (e.g. "Let me review this before we run it.").\
"""
    args_schema: type[BaseModel] = CallArgs

    datasci_config: "OpenDataSciConfig"
    _llm: Any = PrivateAttr()

    @model_validator(mode="after")
    def _build_llm(self) -> "VerifyPythonCodeTool":
        self._llm = bind_structured_output(create_model(self.datasci_config), self._CodeReview)
        return self

    @override
    async def _arun(
        self,
        code: str,
        summary: str,
        communication: str,
        context: str = "",
        **kwargs: Any,
    ) -> str:
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return (
                f"Static check failed [SyntaxError] on line {exc.lineno}: {exc.msg}\n"
                "Fix the syntax error and try again."
            )

        user_content = f"```python\n{code}\n```"
        if context:
            user_content = f"Context: {context}\n\n{user_content}"

        messages = [
            SystemMessage(content=self._REVIEW_SYSTEM_PROMPT),
            HumanMessage(content=user_content),
        ]
        review: VerifyPythonCodeTool._CodeReview = await self._llm.ainvoke(messages)

        return (
            f"VERDICT: {review.verdict}\n\n"
            f"### Correctness\n{review.correctness}\n\n"
            f"### Optimality\n{review.optimality}"
        )


def create_coding_tools(
    sandbox: BaseSandbox,
    *,
    background_task_manager: BackgroundTaskManagerBase | None = None,
    approval_manager: HumanApprovalBaseManager | None = None,
    list_packages: bool = False,
) -> list[BaseTool]:
    """Return the ``execute`` tool bound to *sandbox*, plus ``list_python_libs``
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
    return [execute, *([ListPythonLibsTool(sandbox=sandbox)] if list_packages else [])]


def create_code_verification_tools(datasci_config: "OpenDataSciConfig") -> list[BaseTool]:
    """Return the ``verify_python_code`` tool pre-wired to *datasci_config*'s LLM."""
    return [VerifyPythonCodeTool(datasci_config=datasci_config)]
