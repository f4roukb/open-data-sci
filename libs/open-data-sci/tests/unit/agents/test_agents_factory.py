"""Unit tests for opendatasci.agents.agents_factory."""

from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch


class TestCreateAgent:
    async def test_create_agent_constructs_components_from_path(self, tmp_path: Path) -> None:
        """`create_agent` builds an Agent on the workspace at *path*, usable as an
        async context manager."""
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.context.desktop import DesktopContextStore

        sandbox_stub = MagicMock()

        @asynccontextmanager
        async def _fake_create(*_args, **_kwargs):
            yield sandbox_stub

        data = tmp_path / "data.csv"
        data.write_text("a\n1\n")
        agent = create_agent(str(data))
        agent._sandbox_factory.create = _fake_create  # type: ignore[method-assign]

        with (
            patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
            patch("opendatasci.agents.agents.create_execution_mode_tools", return_value=[]),
            patch("opendatasci.agents.agents.AgentGraphFactory"),
            patch("opendatasci.agents.agents.create_model") as create_primary_mock,
            patch("opendatasci.agents.agents.create_secondary_model") as create_secondary_mock,
        ):
            llm_stub = MagicMock()
            llm_stub.bind_tools.side_effect = lambda _tools: MagicMock()
            create_primary_mock.return_value = llm_stub
            create_secondary_mock.return_value = llm_stub

            async with agent:
                assert agent._workspace.get_reference() == str(tmp_path.resolve())
                assert agent._sandbox is sandbox_stub
                assert isinstance(agent._context_store, DesktopContextStore)

    def test_sandbox_honours_the_code_execution_timeout(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.configs import OpenDataSciConfig

        config = OpenDataSciConfig(desktop_code_exec_timeout=42)
        agent = create_agent(str(tmp_path), config=config)

        assert agent._sandbox_factory._command_timeout == 42


class TestCreateAgentCrossSessionCommunication:
    def test_desktop_by_default(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.communication import DesktopCrossSessionCommunicationManager

        agent = create_agent(str(tmp_path), session_id="s1")
        manager = agent._cross_session_manager
        assert isinstance(manager, DesktopCrossSessionCommunicationManager)
        assert len(manager.agent_id) == 8  # short, unlike session IDs

    def test_disabled_in_cloud_mode(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.configs import OpenDataSciConfig

        agent = create_agent(str(tmp_path), config=OpenDataSciConfig(opendatasci_mode="cloud"))
        assert agent._cross_session_manager is None


class TestCreateAgentPythonEnv:
    def test_desktop_agents_get_a_desktop_environment(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.python_env.desktop import DesktopPythonEnv

        agent = create_agent(str(tmp_path))

        assert isinstance(agent._python_env, DesktopPythonEnv)
        assert agent._sandbox_factory._python_env is agent._python_env

    def test_no_environment_in_cloud_mode(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.configs import OpenDataSciConfig

        agent = create_agent(str(tmp_path), config=OpenDataSciConfig(opendatasci_mode="cloud"))

        assert agent._python_env is None
        assert agent._sandbox_factory._python_env is None

    def test_deep_learning_frameworks_follow_the_config(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.configs import OpenDataSciConfig

        plain = create_agent(str(tmp_path))
        gpu = create_agent(str(tmp_path), config=OpenDataSciConfig(deep_learning=True))

        assert "torch" not in plain._python_env._trusted
        assert "torch" in gpu._python_env._trusted


class TestCreateAgentSkills:
    async def test_desktop_agents_can_load_the_environment_skill(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent

        agent = create_agent(str(tmp_path))

        assert "python-environment" in await agent._skill_store.list_skills()

    async def test_cloud_agents_cannot(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.configs import OpenDataSciConfig

        agent = create_agent(str(tmp_path), config=OpenDataSciConfig(opendatasci_mode="cloud"))

        assert "python-environment" not in await agent._skill_store.list_skills()

    async def test_workspace_skills_are_loadable(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent

        skill = tmp_path / ".opendatasci" / "skills" / "mine"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: mine\ndescription: d\n---\nBody")

        names = await create_agent(str(tmp_path))._skill_store.list_skills()

        assert {"mine", "data-science"} <= set(names)

    async def test_skills_directory_overrides_are_loadable(self, tmp_path: Path) -> None:
        from opendatasci.agents.agents_factory import create_agent
        from opendatasci.configs import OpenDataSciConfig

        skill = tmp_path / "extra" / "theirs"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: theirs\ndescription: d\n---\nBody")
        config = OpenDataSciConfig(skills_directory=tmp_path / "extra")

        names = await create_agent(str(tmp_path), config=config)._skill_store.list_skills()

        assert "theirs" in names
