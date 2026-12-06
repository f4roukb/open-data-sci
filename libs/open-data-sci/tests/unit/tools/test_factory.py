"""Unit tests for opendatasci.tools.factory."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.tools import BaseTool

from opendatasci.communication import BaseCrossSessionCommunicationManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseSandbox, BaseSandboxFactory
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tools.factory import (
    ToolName,
    create_execution_mode_tools,
    create_plan_mode_tools,
    create_self_review_mode_tools,
)
from opendatasci.workspace.base import BaseWorkspace
from opendatasci.workspace.desktop import DesktopWorkspace

# ---------------------------------------------------------------------------
# ToolName enum
# ---------------------------------------------------------------------------


class TestToolName:
    def test_execute_python_value(self) -> None:
        assert ToolName.EXECUTE_PYTHON_CODE == "execute_python_code"

    def test_execute_cli_value(self) -> None:
        assert ToolName.EXECUTE_CLI_COMMAND == "execute_cli_command"

    def test_is_string_subclass(self) -> None:
        assert isinstance(ToolName.EXECUTE_PYTHON_CODE, str)

    def test_all_expected_names_present(self) -> None:
        expected = {
            "execute_python_code",
            "execute_cli_command",
            "load_skill",
            "list_skills",
            "switch_agentic_mode",
            "exit_plan_mode",
            "exit_self_review_mode",
            "task",
            "check_task",
            "list_tasks",
            "stop_task",
            "monitor_task",
            "read_dataset_info",
            "update_dataset_info",
            "profile_dataset",
            "list_workspace_files",
            "render_image",
            "list_python_libs",
            "install_python_packages",
            "web_search",
            "fetch_url",
            "ask_user_mcq",
            "verify_python_code",
            "read_file",
            "edit_file",
            "write_file",
            "list_agents",
            "message_agent",
        }
        actual = {member.value for member in ToolName}
        assert expected == actual

    def test_equality_with_plain_string(self) -> None:
        assert ToolName.TASK == "task"
        assert "task" == ToolName.TASK


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_workspace(has_workspace: bool = False) -> MagicMock:
    # Workspace tools are gated on isinstance(workspace, DesktopWorkspace), so a
    # DesktopWorkspace-spec'd mock opts in and a plain mock opts out.
    wb = MagicMock(spec=DesktopWorkspace) if has_workspace else MagicMock(spec=BaseWorkspace)
    wb.get_reference.return_value = "/tmp/workspace" if has_workspace else None
    return wb


def _make_sandbox() -> MagicMock:
    sb = MagicMock(spec=BaseSandbox)
    sb.execute = AsyncMock()
    sb.execute_cli = AsyncMock()
    return sb


def _make_sandbox_factory() -> MagicMock:
    return MagicMock(spec=BaseSandboxFactory)


def _tools(
    workspace: BaseWorkspace | None = None,
    context_store: BaseContextStore | None = None,
    **kwargs: Any,
) -> list[BaseTool]:
    """``create_execution_mode_tools`` with stub dependencies, overridable by keyword."""
    kwargs.setdefault("skill_store", MagicMock(spec=BaseSkillStore))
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
            patch("opendatasci.tools.factory.create_code_verification_tools", return_value=[]),
        ):
            yield

    def test_default_task_manager_keeps_outputs_in_the_temp_dir(self, tmp_path) -> None:
        from opendatasci.configs import OpenDataSciMode
        from opendatasci.tasks.desktop_task_manager import worker_outputs_dir

        tools = _tools(DesktopWorkspace(tmp_path))
        manager = next(
            t for t in tools if hasattr(t, "background_task_manager")
        ).background_task_manager
        assert manager._output_root == worker_outputs_dir(OpenDataSciMode.DESKTOP)

    def test_includes_core_tools(self) -> None:
        assert {
            "execute_python_code",
            "execute_cli_command",
            "read_dataset_info",
            "update_dataset_info",
            "profile_dataset",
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
        assert "list_workspace_files" in _names(workspace=_make_workspace(has_workspace=True))

    def test_excludes_workspace_tools_for_other_workspaces(self) -> None:
        assert "list_workspace_files" not in _names()

    def test_excludes_render_image_by_default(self) -> None:
        """enable_image_rendering defaults to False — the tool is only offered
        when the TUI has detected real terminal graphics support."""
        assert "render_image" not in _names(workspace=_make_workspace(has_workspace=True))

    def test_includes_render_image_when_enabled_for_a_desktop_workspace(self) -> None:
        names = _names(
            workspace=_make_workspace(has_workspace=True),
            datasci_config=OpenDataSciConfig(enable_image_rendering=True),
        )
        assert "render_image" in names

    def test_excludes_render_image_when_enabled_for_other_workspaces(self) -> None:
        names = _names(datasci_config=OpenDataSciConfig(enable_image_rendering=True))
        assert "render_image" not in names

    def test_includes_exit_plan_mode_when_context_and_session_id_provided(self) -> None:
        names = _names(context_store=MagicMock(spec=BaseContextStore), session_id="sess1")
        assert "switch_agentic_mode" in names
        assert "exit_plan_mode" in names

    def test_excludes_exit_plan_mode_when_no_context(self) -> None:
        names = _names(session_id="sess1")
        assert "switch_agentic_mode" in names
        assert "exit_plan_mode" not in names

    def test_excludes_exit_plan_mode_when_no_session_id(self) -> None:
        names = _names(context_store=MagicMock(spec=BaseContextStore))
        assert "switch_agentic_mode" in names
        assert "exit_plan_mode" not in names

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
        assert "install_python_packages" in names
        assert "list_python_libs" not in names

    def test_without_an_environment_lists_rather_than_installs_packages(self) -> None:
        names = _names()
        assert "list_python_libs" in names
        assert "install_python_packages" not in names

    def test_excludes_mcp_tools_when_config_has_no_urls(self) -> None:
        assert "mcp" not in " ".join(_names(datasci_config=OpenDataSciConfig())).lower()

    def test_cli_tool_has_request_approval_arg(self) -> None:
        config = OpenDataSciConfig()
        with patch(
            "opendatasci.tools.factory.HumanApprovalManager",
            return_value=MagicMock(spec=HumanApprovalBaseManager),
        ) as mock_manager_cls:
            tools = _tools(datasci_config=config)
        mock_manager_cls.assert_called_once_with(config)
        cli_tool = next(t for t in tools if t.name == ToolName.EXECUTE_CLI_COMMAND)
        assert "request_approval" in cli_tool.args

    def test_includes_mode_tools_unconditionally(self) -> None:
        names = _names()
        assert "switch_agentic_mode" in names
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
    "execute_python_code",
    "task",
    "switch_agentic_mode",
    "exit_plan_mode",
    "exit_self_review_mode",
)


class TestCreatePlanModeTools:
    def test_keeps_execution_and_exit_plan_mode_tools(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert names == {"execute_python_code", "exit_plan_mode"}

    def test_excludes_task(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert "task" not in names

    def test_excludes_switch_agentic_mode(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert "switch_agentic_mode" not in names

    def test_excludes_exit_self_review_mode(self) -> None:
        names = {t.name for t in create_plan_mode_tools(_FULL_TOOL_SET)}
        assert "exit_self_review_mode" not in names

    def test_absent_exit_plan_mode_stays_absent(self) -> None:
        """If plan mode was never wired up (no context store), there is nothing to add back in."""
        tools = _fake_tools("execute_python_code", "task", "switch_agentic_mode")
        names = {t.name for t in create_plan_mode_tools(tools)}
        assert "exit_plan_mode" not in names


class TestCreateSelfReviewModeTools:
    def test_keeps_execution_and_exit_self_review_mode_tools(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert names == {"execute_python_code", "exit_self_review_mode"}

    def test_excludes_task(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert "task" not in names

    def test_excludes_switch_agentic_mode(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert "switch_agentic_mode" not in names

    def test_excludes_exit_plan_mode(self) -> None:
        names = {t.name for t in create_self_review_mode_tools(_FULL_TOOL_SET)}
        assert "exit_plan_mode" not in names
