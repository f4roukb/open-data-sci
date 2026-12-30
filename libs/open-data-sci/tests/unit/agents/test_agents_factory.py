"""Unit tests for opendatasci.agents.agents_factory."""

import getpass
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestCreateDesktopAgent:
    async def test_create_desktop_agent_constructs_components_from_path(
        self, tmp_path: Path
    ) -> None:
        """`create_desktop_agent` builds an Agent on the workspace at *path*, usable as an
        async context manager."""
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.context.desktop import DesktopContextStore

        sandbox_stub = MagicMock()

        @asynccontextmanager
        async def _fake_create(*_args, **_kwargs):
            yield sandbox_stub

        data = tmp_path / "data.csv"
        data.write_text("a\n1\n")
        agent = create_desktop_agent(str(data))
        agent._sandbox_factory.create = _fake_create  # type: ignore[method-assign]

        with (
            patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
            patch("opendatasci.agents.agents.create_agent_tools", return_value=[]) as create_tools,
            patch("opendatasci.agents.agents.AgentGraphFactory"),
            patch("opendatasci.agents.agents.create_model") as create_primary_mock,
            patch("opendatasci.agents.agents.create_secondary_model") as create_secondary_mock,
        ):
            llm_stub = MagicMock()
            llm_stub.bind_tools.side_effect = lambda _tools: MagicMock()
            create_primary_mock.return_value = llm_stub

            async with agent:
                assert agent._workspace.get_reference() == str(tmp_path.resolve())
                assert agent._sandbox is sandbox_stub
                assert isinstance(agent._context_store, DesktopContextStore)
                # Workers run on the primary model, approvals on the secondary one.
                assert create_tools.call_args.kwargs["llm"] is llm_stub
                assert (
                    create_tools.call_args.kwargs["secondary_llm"]
                    is create_secondary_mock.return_value
                )

    def test_sandbox_honours_the_code_execution_timeout(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig

        config = OpenDataSciConfig(desktop={"code_exec_timeout": 42})
        agent = create_desktop_agent(str(tmp_path), config=config)

        assert agent._sandbox_factory._command_timeout == 42

    def test_wires_the_desktop_implementations(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.context.desktop import DesktopContextStore
        from opendatasci.tasks.desktop import (
            DesktopBackgroundTaskDetailsStore,
            worker_outputs_dir,
        )
        from opendatasci.tasks.manager import BackgroundTaskManager

        agent = create_desktop_agent(str(tmp_path), session_id="s1")

        assert agent._session_id == "s1"
        assert isinstance(agent._context_store, DesktopContextStore)
        manager = agent._background_task_manager
        assert isinstance(manager, BackgroundTaskManager)
        assert isinstance(manager._store, DesktopBackgroundTaskDetailsStore)
        assert manager._store._output_root == worker_outputs_dir("s1")
        from opendatasci._utils.fs_utils import session_temp_dir
        from opendatasci.inboxes.desktop import DesktopInbox

        inbox = manager._updates_inbox
        assert isinstance(inbox, DesktopInbox)
        assert inbox._folder == session_temp_dir("s1") / "inbox" / "task_updates"
        assert agent.tenant_id == getpass.getuser()

    async def test_saves_the_conversation_in_the_sessions_temp_folder_when_a_run_ends(
        self, tmp_path: Path
    ) -> None:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        from opendatasci._utils.fs_utils import session_temp_dir
        from opendatasci.agents.agents_factory import create_desktop_agent

        agent = create_desktop_agent(str(tmp_path), session_id="s1")
        assert agent._durability == "exit"

        @asynccontextmanager
        async def _fake_create(*_args, **_kwargs):
            yield MagicMock()

        agent._sandbox_factory.create = _fake_create  # type: ignore[method-assign]
        with (
            patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
            patch("opendatasci.agents.agents.create_agent_tools", return_value=[]),
            patch("opendatasci.agents.agents.create_model"),
            patch("opendatasci.agents.agents.create_secondary_model"),
        ):
            async with agent:
                assert isinstance(agent._checkpointer, AsyncSqliteSaver)
        database = session_temp_dir("s1") / "state" / "checkpoints" / "s1.sqlite"
        assert database.is_file()

    async def test_mcp_servers_come_from_the_config(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig
        from opendatasci.integrations.base import StaticMCPServerStore
        from opendatasci.tools.mcp import MCPServerSpec

        servers = [MCPServerSpec(name="a", url="http://a")]
        agent = create_desktop_agent(
            str(tmp_path), config=OpenDataSciConfig(desktop={"mcp_servers": servers})
        )

        assert isinstance(agent._mcp_server_store, StaticMCPServerStore)
        assert await agent._mcp_server_store.list_servers() == servers


class TestDesktopTenantId:
    def test_is_the_os_user(self) -> None:
        from opendatasci.agents.agents_factory import desktop_tenant_id

        assert desktop_tenant_id() == getpass.getuser()

    def test_falls_back_when_the_user_is_unknown(self) -> None:
        from opendatasci.agents.agents_factory import desktop_tenant_id

        with patch("getpass.getuser", side_effect=OSError):
            assert desktop_tenant_id() == "desktop"


class TestCreateDesktopAgentCrossSessionCommunication:
    def test_desktop_by_default(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

        agent = create_desktop_agent(str(tmp_path), session_id="s1")
        manager = agent._cross_session_manager
        assert isinstance(manager, DesktopCrossSessionCommunicationManager)
        assert len(manager.agent_id) == 8  # short, unlike session IDs


class TestCreateDesktopAgentPythonEnv:
    def test_desktop_agents_get_a_desktop_environment(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.python_env.desktop import DesktopPythonEnv

        agent = create_desktop_agent(str(tmp_path))

        assert isinstance(agent._python_env, DesktopPythonEnv)
        assert agent._sandbox_factory._python_env is agent._python_env

    def test_deep_learning_frameworks_follow_the_config(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig

        plain = create_desktop_agent(str(tmp_path))
        gpu = create_desktop_agent(
            str(tmp_path), config=OpenDataSciConfig(desktop={"deep_learning": True})
        )

        assert "torch" not in plain._python_env._trusted
        assert "torch" in gpu._python_env._trusted


class TestCreateDesktopAgentGpuAccess:
    @pytest.mark.parametrize("gpu_access", [True, False])
    def test_code_and_notebooks_follow_the_config(self, tmp_path: Path, gpu_access: bool) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig

        config = OpenDataSciConfig(desktop={"gpu_access": gpu_access})
        agent = create_desktop_agent(str(tmp_path), config=config)

        assert agent._sandbox_factory._gpu_access is gpu_access
        assert agent._notebook_manager._gpu_access is gpu_access


class TestCreateDesktopAgentNotebooks:
    def test_notebooks_live_in_the_workspace_and_use_its_environment(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig
        from opendatasci.notebooks.desktop import DesktopIPythonNotebookManager

        config = OpenDataSciConfig(desktop={"code_exec_timeout": 42, "notebook_cell_timeout": 7})
        agent = create_desktop_agent(str(tmp_path), config=config)

        manager = agent._notebook_manager
        assert isinstance(manager, DesktopIPythonNotebookManager)
        assert manager._workspace_path == tmp_path.resolve()
        assert manager._python_env is agent._python_env
        assert manager._timeout == 7


class TestCreateDesktopAgentNetwork:
    def test_sandboxes_and_notebooks_reach_the_configured_domains(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig

        config = OpenDataSciConfig(desktop={"sandbox_allowed_domains": ["data.gov"]})
        agent = create_desktop_agent(str(tmp_path), config=config)

        assert agent._sandbox_factory._allowed_domains == ["data.gov"]
        assert agent._notebook_manager._allowed_domains == ["data.gov"]


class TestCreateDesktopAgentMode:
    def test_refuses_a_cloud_config(self, tmp_path: Path) -> None:
        from opendatasci import OpenDataSciConfig
        from opendatasci.agents.agents_factory import create_desktop_agent

        with pytest.raises(ValueError, match="needs mode 'desktop', not 'cloud'"):
            create_desktop_agent(str(tmp_path), config=OpenDataSciConfig(mode="cloud"))


class TestCreateDesktopAgentOperatingSystem:
    def test_everything_gets_the_configs(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig, OperatingSystem

        windows = OperatingSystem.WINDOWS
        with patch.object(OpenDataSciConfig, "operating_system", windows):
            agent = create_desktop_agent(str(tmp_path))

        assert agent._sandbox_factory._operating_system is windows
        assert agent._notebook_manager._operating_system is windows
        assert agent._python_env.python_executable.name == "python.exe"
        assert agent._computer_use_manager is None


class TestCreateDesktopAgentComputerUse:
    def test_uses_this_computer_with_screenshots_in_the_sessions_temp_folder(
        self, tmp_path: Path
    ) -> None:
        from opendatasci import OpenDataSciConfig
        from opendatasci._utils.fs_utils import SCREENSHOTS_DIR, session_temp_dir
        from opendatasci.agents.agents_factory import create_desktop_agent

        computer = MagicMock()
        with patch(
            "opendatasci.agents.agents_factory.create_computer_use_manager", return_value=computer
        ) as create:
            agent = create_desktop_agent(str(tmp_path), session_id="s1")
        own = session_temp_dir("s1")
        create.assert_called_once_with(own / SCREENSHOTS_DIR, OpenDataSciConfig().operating_system)
        assert agent._notebook_manager._session_temp_dir == own
        assert agent._computer_use_manager is computer


class TestCreateDesktopAgentSkills:
    async def test_desktop_agents_can_load_the_environment_skill(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent

        agent = create_desktop_agent(str(tmp_path))

        assert "python-environment" in await agent._skill_store.list_skills()

    async def test_workspace_skills_are_loadable(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent

        skill = tmp_path / ".opendatasci" / "skills" / "mine"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: mine\ndescription: d\n---\nBody")

        names = await create_desktop_agent(str(tmp_path))._skill_store.list_skills()

        assert {"mine", "data-science"} <= set(names)

    async def test_skills_directory_overrides_are_loadable(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_desktop_agent
        from opendatasci.configs import OpenDataSciConfig

        skill = tmp_path / "extra" / "theirs"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: theirs\ndescription: d\n---\nBody")
        config = OpenDataSciConfig(skills_directory=tmp_path / "extra")

        names = await create_desktop_agent(str(tmp_path), config=config)._skill_store.list_skills()

        assert "theirs" in names
