"""Unit tests for opendatasci.tools.factory."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.tools import BaseTool

from opendatasci.communication import BaseCrossSessionCommunicationManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.entities.modes import AgentMode
from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseStatelessSandbox, BaseStatelessSandboxFactory
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.coding import ExecuteTool
from opendatasci.tools.computer_use import COMPUTER_USE_TOOL_NAMES
from opendatasci.tools.factory import (
    create_agent_tools,
    mode_tools,
    toggleable_tools,
    warn_about_unknown_tools,
    without_disabled_tools,
)
from opendatasci.tools.mcp import MCPConnections, MCPTool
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
    """``create_agent_tools`` with stub dependencies, overridable by keyword."""
    kwargs.setdefault("skill_store", MagicMock(spec=BaseSkillStore))
    kwargs.setdefault(
        "background_task_manager", BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
    )
    kwargs.setdefault("tool_outputs", ToolOutputQueue())
    kwargs.setdefault("llm", FakeListChatModel(responses=[]))
    kwargs.setdefault("secondary_llm", MagicMock())
    kwargs.setdefault("session_temp_dir", Path("/session"))
    return create_agent_tools(
        workspace or _make_workspace(),
        _make_sandbox(),
        context_store,
        sandbox_factory=_make_sandbox_factory(),
        **kwargs,
    )


def _names(**kwargs: Any) -> set[str]:
    return {t.name for t in _tools(**kwargs)}


# ---------------------------------------------------------------------------
# create_agent_tools
# ---------------------------------------------------------------------------


class TestCreateMainAgentTools:
    @pytest.fixture(autouse=True)
    def _patch_llm_deps(self):
        with (
            patch(
                "opendatasci.tools.factory.HumanApprovalManager",
                return_value=MagicMock(spec=BaseHumanApprovalManager),
            ),
        ):
            yield

    def test_web_tools_only_for_a_desktop_workspace(self) -> None:
        web = {"web_search", "fetch_url"}
        assert web <= _names(workspace=_make_workspace(has_workspace=True))
        assert not web & _names()

    def test_without_a_session_temp_dir_tools_save_and_read_no_results(self) -> None:
        tools = {
            t.name: t
            for t in _tools(workspace=_make_workspace(has_workspace=True), session_temp_dir=None)
        }
        assert not {"web_search", "fetch_url"} & set(tools)
        assert tools["read_file"].readable_dirs == ()  # type: ignore[attr-defined]
        assert tools["view_image"].readable_dirs == ()  # type: ignore[attr-defined]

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

    def test_views_images_only_on_the_desktop(self) -> None:
        assert "view_image" in _names(workspace=_make_workspace(has_workspace=True))
        assert "view_image" not in _names()

    def test_every_mode_can_view_images(self) -> None:
        tools = _tools(
            workspace=_make_workspace(has_workspace=True), tool_outputs=ToolOutputQueue()
        )
        for mode in AgentMode:
            assert "view_image" in {t.name for t in mode_tools(tools, mode)}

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

    def test_workers_get_their_mcp_tools(self) -> None:
        mcp_tools = MagicMock()
        task = next(t for t in _tools(worker_mcp_tools=mcp_tools) if t.name == "task")
        assert task.mcp_tools is mcp_tools  # type: ignore[attr-defined]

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
            datasci_config=OpenDataSciConfig(
                desktop={"database_connections": {"sales": "postgresql://h/db"}}
            ),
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
            datasci_config=OpenDataSciConfig(
                desktop={"database_connections": {"sales": "postgresql://h/db"}}
            ),
        )
        assert "query_database" not in names

    def test_fetch_url_gets_the_configured_credentials(self) -> None:
        config = OpenDataSciConfig(fetch_url_credentials={"api.github.com": "Bearer t"})
        tools = _tools(workspace=_make_workspace(has_workspace=True), datasci_config=config)
        fetch = next(t for t in tools if t.name == "fetch_url")
        assert fetch.credentials == {"api.github.com": "Bearer t"}  # type: ignore[attr-defined]

    def test_excludes_mcp_tools_when_config_has_no_urls(self) -> None:
        assert "mcp" not in " ".join(_names(datasci_config=OpenDataSciConfig())).lower()

    def test_execute_has_run_mode_and_request_approval_args(self) -> None:
        secondary_llm = MagicMock()
        with patch(
            "opendatasci.tools.factory.HumanApprovalManager",
            return_value=MagicMock(spec=BaseHumanApprovalManager),
        ) as mock_manager_cls:
            tools = _tools(secondary_llm=secondary_llm)
        mock_manager_cls.assert_called_once_with(secondary_llm)
        execute = next(t for t in tools if t.name == ExecuteTool.TOOL_NAME)
        assert {"run_mode", "request_approval"} <= set(execute.args)

    def test_includes_mode_tools_unconditionally(self) -> None:
        names = _names()
        assert "switch_mode" in names
        assert "exit_self_review_mode" in names


# ---------------------------------------------------------------------------
# mode_tools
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
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.PLAN)}
        assert names == {"execute", "exit_plan_mode"}

    def test_excludes_task(self) -> None:
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.PLAN)}
        assert "task" not in names

    def test_excludes_switch_mode(self) -> None:
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.PLAN)}
        assert "switch_mode" not in names

    def test_excludes_exit_self_review_mode(self) -> None:
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.PLAN)}
        assert "exit_self_review_mode" not in names

    def test_absent_exit_plan_mode_stays_absent(self) -> None:
        tools = _fake_tools("execute", "task", "switch_mode")
        names = {t.name for t in mode_tools(tools, AgentMode.PLAN)}
        assert "exit_plan_mode" not in names


class TestCreateSelfReviewModeTools:
    def test_keeps_execution_and_exit_self_review_mode_tools(self) -> None:
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.SELF_REVIEW)}
        assert names == {"execute", "exit_self_review_mode"}

    def test_excludes_task(self) -> None:
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.SELF_REVIEW)}
        assert "task" not in names

    def test_excludes_switch_mode(self) -> None:
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.SELF_REVIEW)}
        assert "switch_mode" not in names

    def test_excludes_exit_plan_mode(self) -> None:
        names = {t.name for t in mode_tools(_FULL_TOOL_SET, AgentMode.SELF_REVIEW)}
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
    def test_execution_mode_has_no_notebook_tools_and_no_exits(self) -> None:
        names = {t.name for t in mode_tools(_WITH_NOTEBOOKS, AgentMode.EXECUTION)}
        assert names == {
            "execute",
            "task",
            "read_file",
            "switch_mode",
        }

    def test_notebook_mode_runs_cells_instead_of_commands(self) -> None:
        names = {t.name for t in mode_tools(_WITH_NOTEBOOKS, AgentMode.NOTEBOOK)}
        assert names == {
            "read_file",
            "exit_notebook_mode",
            "edit_notebook_cell",
            "execute_notebook_cell",
        }

    def test_plan_and_self_review_have_no_notebook_tools(self) -> None:
        assert {t.name for t in mode_tools(_WITH_NOTEBOOKS, AgentMode.PLAN)} == {
            "execute",
            "read_file",
            "exit_plan_mode",
        }
        assert {t.name for t in mode_tools(_WITH_NOTEBOOKS, AgentMode.SELF_REVIEW)} == {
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
        for mode in set(AgentMode) - {AgentMode.COMPUTER_USE}:
            assert not computer_use_tools & {t.name for t in mode_tools(_WITH_COMPUTER, mode)}

    def test_computer_use_mode_adds_the_desktop_to_execution(self) -> None:
        assert {t.name for t in mode_tools(_WITH_COMPUTER, AgentMode.COMPUTER_USE)} == {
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


def _mcp_tool(name: str, modes: set[AgentMode]) -> MCPTool:
    return MCPTool(
        name=name,
        description="",
        args_schema={"type": "object", "properties": {}},
        server=MCPServerSpec(name=name, url=f"http://{name}", modes=frozenset(modes)),
        mcp_tool_name=name,
        connections=MCPConnections(),
    )


@pytest.mark.parametrize("mode", AgentMode)
def test_a_servers_tools_are_offered_only_in_its_modes(mode: AgentMode) -> None:
    everywhere, here = _mcp_tool("everywhere", set(AgentMode)), _mcp_tool("here", {mode})
    for other in AgentMode:
        expected = [everywhere, here] if other is mode else [everywhere]
        assert mode_tools([everywhere, here], other) == expected


def test_load_skill_and_switch_mode_leave_skills_in_the_agents_queue() -> None:
    outputs = ToolOutputQueue()
    tools = {t.name: t for t in _tools(tool_outputs=outputs)}
    assert tools["load_skill"].tool_outputs is outputs  # type: ignore[attr-defined]
    assert tools["switch_mode"].tool_outputs is outputs  # type: ignore[attr-defined]


def test_a_misspelled_tool_name_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    warn_about_unknown_tools(["execute", "query_database", "web_serch"])
    [record] = caplog.records
    assert "'web_serch'" in record.getMessage()
    assert "Did you mean 'web_search'?" in record.getMessage()
