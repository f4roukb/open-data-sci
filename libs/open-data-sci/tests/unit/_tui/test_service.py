"""Unit tests for opendatasci._tui.service.OpenDataSci."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from opendatasci._tui.service import OpenDataSciTuiService
from opendatasci.agents.agents import Invocation

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_agent() -> MagicMock:
    agent = MagicMock()
    agent.clear_chat_history = AsyncMock()
    agent.compact_chat_history = AsyncMock(return_value="(no conversation to compact)")
    agent.rewind_turn = AsyncMock()

    return agent


def _make_service(
    workspace_path: Path | None = None,
) -> tuple[OpenDataSciTuiService, MagicMock]:
    agent = _make_mock_agent()
    svc = OpenDataSciTuiService(agent=agent, workspace_path=workspace_path)
    return svc, agent


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------


class TestOpenDataSciServiceInit:
    def test_agent_is_stored(self) -> None:
        svc, agent = _make_service()
        assert svc._agent is agent

    def test_exposes_the_agents_cross_session_manager(self) -> None:
        svc, agent = _make_service()
        assert svc.cross_session_manager is agent.cross_session_manager

    def test_exposes_the_agents_builtin_tools(self) -> None:
        svc, agent = _make_service()
        agent.builtin_tools = {"bash": "Run a shell command"}
        assert svc.builtin_tools == {"bash": "Run a shell command"}


class TestOpenDataSciServiceIsUserInputRequired:
    async def test_awaits_the_agent(self) -> None:
        svc, agent = _make_service()
        agent.is_user_input_required = AsyncMock(return_value=True)
        assert await svc.is_user_input_required() is True


# ---------------------------------------------------------------------------
# astream
# ---------------------------------------------------------------------------


class TestOpenDataSciServiceAstream:
    async def test_astream_delegates_to_agent(self) -> None:
        svc, agent = _make_service()
        fake_event = MagicMock()

        async def _fake_astream(query: str):
            yield fake_event

        agent.astream = _fake_astream

        events = [e async for e in svc.astream(Invocation.from_text("test query"))]
        assert fake_event in events

    async def test_astream_passes_query_to_agent(self) -> None:
        svc, agent = _make_service()
        received_queries: list[Invocation] = []

        async def _fake_astream(query: Invocation):
            received_queries.append(query)
            return
            yield  # make it a generator

        agent.astream = _fake_astream

        async for _ in svc.astream(Invocation.from_text("my special query")):
            pass

        assert len(received_queries) == 1
        assert received_queries[0].content == [{"type": "text", "text": "my special query"}]


# ---------------------------------------------------------------------------
# get_workspace_files
# ---------------------------------------------------------------------------


class TestOpenDataSciCLIServiceGetWorkspaceFiles:
    def test_returns_empty_list_when_no_workspace_path(self) -> None:
        svc, _ = _make_service(workspace_path=None)
        assert svc.get_workspace_files() == []

    def test_returns_file_names(self, tmp_path: Path) -> None:
        (tmp_path / "alpha.csv").touch()
        (tmp_path / "beta.xlsx").touch()
        svc, _ = _make_service(workspace_path=tmp_path)

        files = svc.get_workspace_files()

        assert "alpha.csv" in files
        assert "beta.xlsx" in files

    def test_directories_suffixed_with_slash(self, tmp_path: Path) -> None:
        (tmp_path / "subdir").mkdir()
        svc, _ = _make_service(workspace_path=tmp_path)

        files = svc.get_workspace_files()

        assert "subdir/" in files

    def test_files_sorted_dirs_last(self, tmp_path: Path) -> None:
        (tmp_path / "aaa").mkdir()
        (tmp_path / "file.csv").touch()
        svc, _ = _make_service(workspace_path=tmp_path)

        files = svc.get_workspace_files()

        assert files.index("file.csv") < files.index("aaa/")

    def test_returns_empty_list_on_iterdir_error(self, tmp_path: Path) -> None:
        mock_path = MagicMock(spec=Path)
        mock_path.iterdir = MagicMock(side_effect=PermissionError("denied"))
        svc, _ = _make_service(workspace_path=mock_path)

        assert svc.get_workspace_files() == []


# ---------------------------------------------------------------------------
# clear_context
# ---------------------------------------------------------------------------


class TestOpenDataSciServiceClearContext:
    async def test_clear_context_calls_clear_chat_history(self) -> None:
        svc, agent = _make_service()
        await svc.clear_context()
        agent.clear_chat_history.assert_awaited_once()


# ---------------------------------------------------------------------------
# rewind_turn
# ---------------------------------------------------------------------------


class TestOpenDataSciServiceRewindTurn:
    async def test_rewind_turn_delegates_to_agent(self) -> None:
        svc, agent = _make_service()
        await svc.rewind_turn()
        agent.rewind_turn.assert_awaited_once()


# ---------------------------------------------------------------------------
# compact_chat_history
# ---------------------------------------------------------------------------


class TestOpenDataSciServiceCompactConversation:
    async def test_compact_chat_history_delegates_to_agent(self) -> None:
        svc, agent = _make_service()
        agent.compact_chat_history = AsyncMock(return_value="agent summary")
        result = await svc.compact_chat_history()
        agent.compact_chat_history.assert_awaited_once()
        assert result == "agent summary"

    async def test_compact_chat_history_forwards_instructions(self) -> None:
        svc, agent = _make_service()
        await svc.compact_chat_history("keep the AUCs")
        agent.compact_chat_history.assert_awaited_once_with(instructions="keep the AUCs")
