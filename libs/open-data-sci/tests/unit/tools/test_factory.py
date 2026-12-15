"""Unit tests for opendatasci.tools.factory."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.tools import BaseTool

from opendatasci.communication import BaseCrossSessionCommunicationManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseStatelessSandbox, BaseStatelessSandboxFactory
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tasks.desktop import DesktopBackgroundTaskManager
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.coding import ExecuteTool
from opendatasci.tools.computer_use import COMPUTER_USE_TOOL_NAMES
from opendatasci.tools.factory import (
    create_computer_use_mode_tools,
    create_default_mode_tools,
    create_execution_mode_tools,
    create_notebook_mode_tools,
    create_plan_mode_tools,
    create_self_review_mode_tools,
    toggleable_tools,
    without_disabled_tools,
)
from opendatasci.tools.mcp import MCPServerSpec, MCPTool, _build_args_model
from opendatasci.tools.notebooks import NOTEBOOK_TOOL_NAMES
from opendatasci.workspace.base import BaseWorkspace
from tests.unit.computer_use.test_base import FakeComputer
from tests.unit.notebooks.test_desktop import FakeKernels

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_workspace(has_workspace: bool = False) -> MagicMock:
    # Workspace tools need a directory on this machine (``local_directory``).
    wb = MagicMock(spec=BaseWorkspace)
    wb.get_reference.return_value = "/tmp/workspace" if has_workspace else "s3://b/w/"
    wb.local_directory = Path("/tmp/workspace") if has_workspace else None
    return wb


def _make_sandbox() -> MagicMock:
    sb = MagicMock(spec=BaseStatelessSandbox)
    sb.execute_python = AsyncMock()
    sb.execute_command = AsyncMock()
    return sb


def _make_sandbox_factory() -> MagicMock:
    return MagicMock(spec=BaseStatelessSandboxFactory)


def _tools(
    workspace: BaseWorkspace | None = None,
    context_store: BaseContextStore | None = None,
    **kwargs: Any,
) -> list[BaseTool]:
    """``create_execution_mode_tools`` with stub dependencies, overridable by keyword."""
    kwargs.setdefault("skill_store", MagicMock(spec=BaseSkillStore))
    kwargs.setdefault("background_task_manager", DesktopBackgroundTaskManager())
    return create_execution_mode_tools(
        workspace or _make_workspace(),
        _make_sandbox(),
        context_store,
        sandbox_factory=_make_sandbox_factory(),
        **kwargs,
    )


def _names(**kwargs: Any) -> set[str]:
    return {t.name for t in _tools(**kwargs)}


# ---------------------------------------------------------------------------
# create_execution_mode_tools
# ---------------------------------------------------------------------------


class TestCreateMainAgentTools:
    @pytest.fixture(autouse=True)
    def _patch_llm_deps(self):
        with (
            patch(
                "opendatasci.tools.factory.HumanApprovalManager",
                return_value=MagicMock(spec=HumanApprovalBaseManager),
            ),
        ):
            yield

    def test_notebooks_with_a_notebook_manager(self, tmp_path: Path) -> None:
        notebook_tools = NOTEBOOK_TOOL_NAMES | {"exit_notebook_mode"}
        assert notebook_tools <= _names(notebook_manager=FakeKernels(tmp_path))
        assert not notebook_tools & _names()

    def test_computer_use_with_a_computer_and_a_desktop_workspace(self, tmp_path: Path) -> None:
        computer_use_tools = COMPUTER_USE_TOOL_NAMES | {"exit_computer_use_mode"}
        computer = FakeComputer(tmp_path)
        assert computer_use_tools <= _names(
            workspace=_make_workspace(has_workspace=True),
            computer_use_manager=computer,
            tool_outputs=ToolOutputQueue(),
        )
        assert not computer_use_tools & _names(
            computer_use_manager=computer, tool_outputs=ToolOutputQueue()
        )
        assert not computer_use_tools & _names(workspace=_make_workspace(has_workspace=True))

    def test_screenshots_need_somewhere_to_go(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="tool_outputs"):
            _tools(
                workspace=_make_workspace(has_workspace=True),
                computer_use_manager=FakeComputer(tmp_path),
            )

    def test_includes_core_tools(self) -> None:
        assert {
            "execute",
            "read_dataset_info",
            "update_dataset_info",
            "load_skill",
            "list_skills",
            "read_file",
            "edit_file",
            "write_file",
            "task",
            "check_task",
            "list_tasks",
            "stop_task",
            "web_search",
            "fetch_url",
            "ask_user_mcq",
        } <= _names()

    def test_includes_workspace_tools_for_a_desktop_workspace(self) -> None:
        names = _names(workspace=_make_workspace(has_workspace=True))
        assert {"list_workspace_files", "grep"} <= names

    def test_excludes_workspace_tools_for_other_workspaces(self) -> None:
        names = _names()
        assert "list_workspace_files" not in names
        assert "grep" not in names

    def test_profiles_datasets_only_on_the_desktop(self) -> None:
        assert "profile_dataset" in _names(workspace=_make_workspace(has_workspace=True))
        assert "profile_dataset" not in _names()

    def test_plan_mode_needs_no_context_store(self) -> None:
        names = _names()
        assert "switch_mode" in names
        assert "exit_plan_mode" in names

    def test_excludes_agent_messaging_without_a_manager(self) -> None:
        tools = _tools()
        assert not {t.name for t in tools} & {"list_agents", "message_agent"}
        edit = next(t for t in tools if t.name == "edit_file")
        assert edit.agent_messaging is False  # type: ignore[attr-defined]

    def test_includes_agent_messaging_with_a_manager(self) -> None:
        tools = _tools(cross_session_manager=MagicMock(spec=BaseCrossSessionCommunicationManager))
        assert {"list_agents", "message_agent"} <= {t.name for t in tools}
        edit = next(t for t in tools if t.name == "edit_file")
        assert edit.agent_messaging is True  # type: ignore[attr-defined]

    def test_workers_get_the_agents_messaging(self) -> None:
        manager = MagicMock(spec=BaseCrossSessionCommunicationManager)
        task = next(t for t in _tools(cross_session_manager=manager) if t.name == "task")
        assert task.cross_session_manager is manager  # type: ignore[attr-defined]

    def test_with_an_environment_installs_rather_than_lists_packages(self) -> None:
        names = _names(python_env=MagicMock(spec=BasePythonEnv))
        assert "install_from_pypi" in names
        assert "list_python_packages" not in names

    def test_without_an_environment_lists_rather_than_installs_packages(self) -> None:
        names = _names()
        assert "list_python_packages" in names
        assert "install_from_pypi" not in names

    def test_queries_configured_databases_on_the_desktop(self) -> None:
        names = _names(
            workspace=_make_workspace(has_workspace=True),
            python_env=MagicMock(spec=BasePythonEnv),
            datasci_config=OpenDataSciConfig(database_connections={"sales": "postgresql://h/db"}),
        )
        assert "query_database" in names

    def test_no_database_tool_without_connections(self) -> None:
        names = _names(
            workspace=_make_workspace(has_workspace=True), python_env=MagicMock(spec=BasePythonEnv)
        )
        assert "query_database" not in names

    def test_no_database_tool_without_an_environment_to_run_queries(self) -> None:
        names = _names(
            workspace=_make_workspace(has_workspace=True),
            datasci_config=OpenDataSciConfig(database_connections={"sales": "postgresql://h/db"}),
        )
        assert "query_database" not in names

    def test_excludes_mcp_tools_when_config_has_no_urls(self) -> None:
        assert "mcp" not in " ".join(_names(datasci_config=OpenDataSciConfig())).lower()

    def test_execute_has_run_mode_and_request_approval_args(self) -> None:
        config = OpenDataSciConfig()
        with patch(
            "opendatasci.tools.factory.HumanApprovalManager",
            return_value=MagicMock(spec=HumanApprovalBaseManager),
        ) as mock_manager_cls:
            tools = _tools(datasci_config=config)
        mock_manager_cls.assert_called_once_with(config)
        execute = next(t for t in tools if t.name == ExecuteTool.TOOL_NAME)
        assert {"run_mode", "request_approval"} <= set(execute.args)

    def test_includes_mode_tools_unconditionally(self) -> None:
        names = _names()
        assert "switch_mode" in names
        assert "exit_self_review_mode" in names


# ---------------------------------------------------------------------------
# create_plan_mode_tools / create_self_review_mode_tools
# ---------------------------------------------------------------------------


def _fake_tools(*names: str) -> list[MagicMock]:
    tools = []
    for name in names:
        tool = MagicMock()
        tool.name = name
        tools.append(tool)
    return tools


_FULL_TOOL_SET = _fake_tools(
    "execute",
    "task",
    "switch_mode",
    "exit_plan_mode",
    "exit_self_review_mode",
)


class TestCreatePlanModeTools:
    def test_keeps_execution_and_exit_plan_mode_tools(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert names == {"execute", "exit_plan_mode"}

    def test_excludes_task(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert "task" not in names

    def test_excludes_switch_mode(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert "switch_mode" not in names

    def test_excludes_exit_self_review_mode(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert "exit_self_review_mode" not in names

    def test_absent_exit_plan_mode_stays_absent(self) -> None:
        tools = _fake_tools("execute", "task", "switch_mode")
        names = {t.name for t in create_plan_mode_tools(tools)}
        assert "exit_plan_mode" not in names


class TestCreateSelfReviewModeTools:
    def test_keeps_execution_and_exit_self_review_mode_tools(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert names == {"execute", "exit_self_review_mode"}

    def test_excludes_task(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert "task" not in names

    def test_excludes_switch_mode(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert "switch_mode" not in names

    def test_excludes_exit_plan_mode(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert "exit_plan_mode" not in names


_WITH_NOTEBOOKS = _fake_tools(
    "execute",
    "task",
    "read_file",
    "switch_mode",
    "exit_plan_mode",
    "exit_self_review_mode",
    "exit_notebook_mode",
    "edit_notebook_cell",
    "execute_notebook_cell",
)


class TestNotebookModeTools:
    def test_execution_mode_has_no_notebook_tools(self) -> None:
        names = {t.name for t in create_default_mode_tools(_WITH_NOTEBOOKS)}
        assert names == {
            "execute",
            "task",
            "read_file",
            "switch_mode",
            "exit_plan_mode",
            "exit_self_review_mode",
        }

    def test_notebook_mode_runs_cells_instead_of_commands(self) -> None:
        names = {t.name for t in create_notebook_mode_tools(_WITH_NOTEBOOKS)}
        assert names == {
            "read_file",
            "exit_notebook_mode",
            "edit_notebook_cell",
            "execute_notebook_cell",
        }

    def test_plan_and_self_review_have_no_notebook_tools(self) -> None:
        assert {t.name for t in create_plan_mode_tools(_WITH_NOTEBOOKS)} == {
            "execute",
            "read_file",
            "exit_plan_mode",
        }
        assert {t.name for t in create_self_review_mode_tools(_WITH_NOTEBOOKS)} == {
            "execute",
            "read_file",
            "exit_self_review_mode",
        }

    def test_the_notebook_exit_follows_switch_mode(self) -> None:
        assert "exit_notebook_mode" in {
            t.name for t in without_disabled_tools(_WITH_NOTEBOOKS, ["exit_notebook_mode"])
        }
        assert "exit_notebook_mode" not in {
            t.name for t in without_disabled_tools(_WITH_NOTEBOOKS, ["switch_mode"])
        }
        assert "exit_notebook_mode" not in toggleable_tools(_WITH_NOTEBOOKS)


_WITH_COMPUTER = _fake_tools(
    "execute",
    "task",
    "switch_mode",
    "exit_plan_mode",
    "exit_self_review_mode",
    "exit_notebook_mode",
    "edit_notebook_cell",
    "exit_computer_use_mode",
    "open_file_on_screen",
    "take_screenshot",
)


class TestComputerUseModeTools:
    def test_only_computer_use_mode_has_its_tools(self) -> None:
        computer_use_tools = {"exit_computer_use_mode", "open_file_on_screen", "take_screenshot"}
        for mode_tools in (
            create_default_mode_tools,
            create_plan_mode_tools,
            create_self_review_mode_tools,
            create_notebook_mode_tools,
        ):
            assert not computer_use_tools & {t.name for t in mode_tools(_WITH_COMPUTER)}

    def test_computer_use_mode_adds_the_desktop_to_execution(self) -> None:
        assert {t.name for t in create_computer_use_mode_tools(_WITH_COMPUTER)} == {
            "execute",
            "task",
            "exit_computer_use_mode",
            "open_file_on_screen",
            "take_screenshot",
        }

    def test_the_computer_use_exit_follows_switch_mode(self) -> None:
        assert "exit_computer_use_mode" in {
            t.name for t in without_disabled_tools(_WITH_COMPUTER, ["exit_computer_use_mode"])
        }
        assert "exit_computer_use_mode" not in {
            t.name for t in without_disabled_tools(_WITH_COMPUTER, ["switch_mode"])
        }
        assert "exit_computer_use_mode" not in toggleable_tools(_WITH_COMPUTER)


# ---------------------------------------------------------------------------
# without_disabled_tools / toggleable_tools — /config > Tools
# ---------------------------------------------------------------------------


class TestDisabledTools:
    def test_drops_the_disabled_tools(self) -> None:
        names = {t.name for t in without_disabled_tools(_FULL_TOOL_SET, ["task"])}
        assert names == {"execute", "switch_mode", "exit_plan_mode", "exit_self_review_mode"}

    def test_a_mode_can_always_be_left_while_it_can_be_entered(self) -> None:
        tools = without_disabled_tools(_FULL_TOOL_SET, ["exit_plan_mode"])
        assert "exit_plan_mode" in {t.name for t in tools}

    def test_disabling_switch_mode_drops_the_exits_too(self) -> None:
        names = {t.name for t in without_disabled_tools(_FULL_TOOL_SET, ["switch_mode"])}
        assert names == {"execute", "task"}

    def test_the_exits_are_not_toggleable(self) -> None:
        assert list(toggleable_tools(_FULL_TOOL_SET)) == ["execute", "task", "switch_mode"]

    def test_each_comes_with_the_first_paragraph_of_its_description(self) -> None:
        (tool,) = _fake_tools("execute")
        tool.description = "Run Python code\nin the sandbox.\n\nDetails for the model."
        assert toggleable_tools([tool]) == {"execute": "Run Python code in the sandbox."}


# ---------------------------------------------------------------------------
# MCP servers' modes
# ---------------------------------------------------------------------------


def _mcp_tool(name: str, **modes: bool) -> MCPTool:
    return MCPTool(
        name=name,
        description="",
        args_schema=_build_args_model(name, {}),
        server=MCPServerSpec(name=name, url=f"http://{name}", **modes),
        mcp_tool_name=name,
    )


_MODE_TOOLS = {
    "enable_in_execution_mode": create_default_mode_tools,
    "enable_in_plan_mode": create_plan_mode_tools,
    "enable_in_self_review_mode": create_self_review_mode_tools,
    "enable_in_notebook_mode": create_notebook_mode_tools,
    "enable_in_computer_use_mode": create_computer_use_mode_tools,
}


class TestServerAgenticModes:
    @pytest.mark.parametrize("toggle", list(_MODE_TOOLS))
    def test_a_server_off_in_a_mode_has_no_tools_there(self, toggle: str) -> None:
        tools = [_mcp_tool("on"), _mcp_tool("off", **{toggle: False})]
        for mode_flag, mode_tools in _MODE_TOOLS.items():
            names = {t.name for t in mode_tools(tools)}
            expected = {"on"} if mode_flag == toggle else {"on", "off"}
            assert names == expected, mode_flag

    def test_a_server_attached_to_computer_use_mode_only(self) -> None:
        modes = {toggle: toggle == "enable_in_computer_use_mode" for toggle in _MODE_TOOLS}
        tools = [_mcp_tool("cu", **modes)]
        offered = {toggle for toggle, mode_tools in _MODE_TOOLS.items() if mode_tools(tools)}
        assert offered == {"enable_in_computer_use_mode"}
