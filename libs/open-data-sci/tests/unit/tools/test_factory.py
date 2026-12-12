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
from opendatasci.sandbox.base import BaseSandbox, BaseSandboxFactory
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tasks.desktop_task_manager import DesktopBackgroundTaskManager
from opendatasci.tools.coding import ExecuteTool
from opendatasci.tools.factory import (
    create_execution_mode_tools,
    create_plan_mode_tools,
    create_self_review_mode_tools,
)
from opendatasci.workspace.base import BaseWorkspace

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

    def test_excludes_render_image_by_default(self) -> None:
        """enable_image_rendering defaults to False — the tool is only offered
        when the TUI has detected real terminal graphics support."""
        assert "render_image" not in _names(workspace=_make_workspace(has_workspace=True))

    def test_profiles_datasets_only_on_the_desktop(self) -> None:
        assert "profile_dataset" in _names(workspace=_make_workspace(has_workspace=True))
        assert "profile_dataset" not in _names()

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
        assert "switch_mode" in names
        assert "exit_plan_mode" in names

    def test_excludes_exit_plan_mode_when_no_context(self) -> None:
        names = _names(session_id="sess1")
        assert "switch_mode" in names
        assert "exit_plan_mode" not in names

    def test_excludes_exit_plan_mode_when_no_session_id(self) -> None:
        names = _names(context_store=MagicMock(spec=BaseContextStore))
        assert "switch_mode" in names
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
        """If plan mode was never wired up (no context store), there is nothing to add back in."""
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
