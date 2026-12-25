"""Unit tests for opendatasci.agents.desktop_sessions."""

import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from langgraph.graph import StateGraph

from opendatasci._utils.fs_utils import session_temp_dir
from opendatasci._utils.message_utils import to_text_content_blocks
from opendatasci.agents.desktop_sessions import (
    list_desktop_conversations,
    open_desktop_checkpointer,
)
from opendatasci.agents.states import AgentState
from opendatasci.memory.messages import AgentMessage, UserMessage


@pytest.fixture(autouse=True)
def tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The system temp folder, where every desktop session keeps its own."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def own(tmp: Path) -> Iterator[Path]:
    """This desktop session's temp folder."""
    folder = session_temp_dir("own")
    with patch("opendatasci.agents.desktop_sessions.session_temp_dir", return_value=folder):
        yield folder


def _graph(checkpointer: object) -> object:
    builder = StateGraph(AgentState)
    builder.add_node("noop", lambda _state: {})
    builder.set_entry_point("noop")
    return builder.compile(checkpointer=checkpointer)  # type: ignore[arg-type]


async def _save(
    temp_folder: Path, workspace: Path, session_id: str, user_message: str | None
) -> None:
    """Save a conversation as the desktop session in *temp_folder* would."""
    with patch("opendatasci.agents.desktop_sessions.session_temp_dir", return_value=temp_folder):
        async with open_desktop_checkpointer(workspace, session_id) as saver:
            if user_message is None:
                return
            graph = _graph(saver)
            await graph.aupdate_state(  # type: ignore[attr-defined]
                {"configurable": {"thread_id": session_id}},
                {
                    "messages": [
                        UserMessage(content=to_text_content_blocks(user_message)),
                        AgentMessage(content="answer"),
                    ]
                },
                as_node="noop",
            )


class TestOpenDesktopCheckpointer:
    async def test_saves_in_the_folder_of_its_session(self, tmp: Path) -> None:
        async with open_desktop_checkpointer(tmp / "data", "s1"):
            pass
        assert (session_temp_dir("s1") / "state" / "checkpoints" / "s1.sqlite").is_file()

    async def test_saves_in_the_sessions_temp_folder(self, own: Path, tmp: Path) -> None:
        await _save(own, tmp / "data", "s1", "hello")
        folder = own / "state" / "checkpoints"
        assert (folder / "s1.sqlite").is_file()
        assert json.loads((folder / "s1.json").read_text()) == {"workspace": str(tmp / "data")}

    async def test_reopening_keeps_the_conversation(self, own: Path, tmp: Path) -> None:
        await _save(own, tmp / "data", "s1", "hello")
        async with open_desktop_checkpointer(tmp / "data", "s1") as saver:
            assert await saver.aget_tuple({"configurable": {"thread_id": "s1"}}) is not None


class TestListDesktopConversations:
    async def test_lists_other_sessions_of_the_workspace_newest_first(
        self, own: Path, tmp: Path
    ) -> None:
        await _save(session_temp_dir("a"), tmp / "data", "older", "first question")
        await _save(session_temp_dir("b"), tmp / "data", "newer", "second question")
        conversations = await list_desktop_conversations(tmp / "data")
        assert [(c.session_id, c.first_message) for c in conversations] == [
            ("newer", "second question"),
            ("older", "first question"),
        ]
        assert conversations[0].updated_at > conversations[1].updated_at

    async def test_skips_other_workspaces(self, own: Path, tmp: Path) -> None:
        await _save(session_temp_dir("a"), tmp / "elsewhere", "s", "hello")
        assert await list_desktop_conversations(tmp / "data") == []

    async def test_skips_empty_conversations(self, own: Path, tmp: Path) -> None:
        await _save(session_temp_dir("a"), tmp / "data", "s", None)
        assert await list_desktop_conversations(tmp / "data") == []

    async def test_skips_the_current_one(self, own: Path, tmp: Path) -> None:
        await _save(own, tmp / "data", "current", "hello")
        await _save(own, tmp / "data", "earlier", "before")
        conversations = await list_desktop_conversations(tmp / "data", current_session_id="current")
        assert [c.session_id for c in conversations] == ["earlier"]

    async def test_skips_unreadable_ones(self, own: Path, tmp: Path) -> None:
        folder = session_temp_dir("a") / "state" / "checkpoints"
        folder.mkdir(parents=True)
        (folder / "s.json").write_text(json.dumps({"workspace": str(tmp / "data")}))
        (folder / "s.sqlite").write_text("not a database")
        (folder / "t.json").write_text("not json")
        assert await list_desktop_conversations(tmp / "data") == []
