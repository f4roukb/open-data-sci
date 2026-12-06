"""Unit tests for opendatasci.communication.desktop."""

import json
import multiprocessing
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from opendatasci.communication.base import (
    AgentType,
    InterAgentMessage,
    new_agent_id,
    to_agent_to_agent_message,
)
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

Manager = DesktopCrossSessionCommunicationManager


def _messaging_dir() -> Path:
    return Path(tempfile.gettempdir()) / "opendatasci" / "agent_messaging"


def _manager(workspace: Path, agent_id: str) -> Manager:
    return Manager(workspace).for_agent(agent_id)


class TestPresence:
    async def test_lists_other_running_agents_only(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b"), _manager(tmp_path, "c"):
            assert sorted(info.agent_id for info in await a.list_agents()) == ["b", "c"]

    async def test_stopped_agent_is_not_listed(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            async with _manager(tmp_path, "b"):
                pass
            assert await a.list_agents() == []

    async def test_agent_of_a_dead_process_is_not_listed(self, tmp_path: Path) -> None:
        process = multiprocessing.get_context("spawn").Process(target=os.getpid)
        process.start()
        process.join()
        dead = _messaging_dir() / "ghost"
        (dead / "inbox").mkdir(parents=True)
        (dead / "presence.json").write_text(
            json.dumps(
                {
                    "pid": process.pid,
                    "workspace": str(tmp_path.resolve()),
                    "started_at": "2026-01-01T00:00:00+00:00",
                }
            )
        )
        async with _manager(tmp_path, "a") as a:
            assert await a.list_agents() == []
        assert not dead.exists()

    async def test_agents_in_other_workspaces_are_not_listed(self, tmp_path: Path) -> None:
        async with (
            _manager(tmp_path / "one", "a") as a,
            _manager(tmp_path / "two", "b"),
        ):
            assert await a.list_agents() == []
            with pytest.raises(LookupError):
                await a.send("hi", agent_id="b")

    async def test_nothing_is_written_to_the_workspace(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b"):
            await a.send("hi", agent_id="b")
            assert list(tmp_path.iterdir()) == []

    async def test_reports_the_start_time(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b"):
            (info,) = await a.list_agents()
            assert info.started_at.tzinfo is not None


class TestMessaging:
    async def test_direct_message(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b") as b:
            assert await a.send("hello", agent_id="b") == ["b"]
            assert b.has_messages()
            (message,) = await b.receive()
            assert (message.sender_id, message.content) == ("a", "hello")
            assert message.sent_at.tzinfo is not None

    async def test_message_file_in_the_recipients_inbox(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b") as b:
            await a.send("hello", agent_id="b")
            inbox = _messaging_dir() / "b" / "inbox"
            (path,) = inbox.iterdir()
            timestamp, message_id = path.stem.split("-")
            assert len(timestamp) == 20 and timestamp.isdigit()
            data = json.loads(path.read_text())
            assert data["message_id"] == message_id
            assert (data["sender_id"], data["content"]) == ("a", "hello")
            (message,) = await b.receive()
            assert message.message_id == message_id

    def test_recipient_sees_metadata_then_who_messaged(self) -> None:
        message = InterAgentMessage(
            message_id="m1",
            sender_id="3f9c2a7e",
            content="Done with sales.csv.",
            sent_at=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
        )
        metadata, text = to_agent_to_agent_message(message).render().content
        assert metadata["text"].startswith("<message_metadata><origin>agent</origin>")
        assert text["text"] == "Agent 3f9c2a7e messaged you:\n\nDone with sales.csv."
        assert text["text"] == message.for_recipient()

    async def test_receive_drains_the_inbox(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b") as b:
            await a.send("hello", agent_id="b")
            await b.receive()
            assert not b.has_messages()
            assert await b.receive() == []

    async def test_messages_arrive_in_order(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a, _manager(tmp_path, "b") as b:
            for i in range(5):
                await a.send(f"m{i}", agent_id="b")
            assert [m.content for m in await b.receive()] == [f"m{i}" for i in range(5)]

    async def test_broadcast_reaches_every_other_agent(self, tmp_path: Path) -> None:
        async with (
            _manager(tmp_path, "a") as a,
            _manager(tmp_path, "b") as b,
            _manager(tmp_path, "c") as c,
        ):
            assert sorted(await a.send("all", agent_id=None)) == ["b", "c"]
            assert [m.content for m in await b.receive()] == ["all"]
            assert [m.content for m in await c.receive()] == ["all"]
            assert await a.receive() == []

    async def test_broadcast_with_nobody_else(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            assert await a.send("anyone?", agent_id=None) == []

    async def test_cannot_message_itself(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            with pytest.raises(ValueError):
                await a.send("me", agent_id="a")

    async def test_unknown_agent(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a") as a:
            with pytest.raises(LookupError):
                await a.send("hi", agent_id="nobody")

    async def test_stopping_removes_the_inbox(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "a"):
            pass
        assert not (_messaging_dir() / "a").exists()

    async def test_agent_id(self, tmp_path: Path) -> None:
        assert _manager(tmp_path, "a").agent_id == "a"


class TestWorkers:
    async def test_worker_in_the_same_workspace(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "main") as main:
            async with main.for_agent("w1", AgentType.WORKER) as worker:
                assert worker.agent_id == "w1"
                (info,) = await main.list_agents()
                assert (info.agent_id, info.agent_type) == ("w1", AgentType.WORKER)
                await worker.send("done with a.csv", agent_id="main")
                await main.send("thanks", agent_id="w1")
                assert [m.content for m in await main.receive()] == ["done with a.csv"]
                assert [m.content for m in await worker.receive()] == ["thanks"]
                (parent,) = await worker.list_agents()
                assert parent.agent_type == AgentType.AGENT
            assert await main.list_agents() == []


class TestNewAgentId:
    def test_short_and_unique(self) -> None:
        ids = {new_agent_id() for _ in range(100)}
        assert len(ids) == 100
        assert all(len(i) == 8 and int(i, 16) >= 0 for i in ids)


def _send_from_another_process(workspace: str) -> None:
    import asyncio

    async def run() -> None:
        async with _manager(Path(workspace), "sender") as sender:
            assert [a.agent_id for a in await sender.list_agents()] == ["receiver"]
            await sender.send("hello from another process", agent_id="receiver")

    asyncio.run(run())


class TestAcrossProcesses:
    async def test_message_from_another_process(self, tmp_path: Path) -> None:
        async with _manager(tmp_path, "receiver") as receiver:
            process = multiprocessing.get_context("spawn").Process(
                target=_send_from_another_process, args=(str(tmp_path),)
            )
            process.start()
            process.join(timeout=60)
            assert process.exitcode == 0
            (message,) = await receiver.receive()
            assert (message.sender_id, message.content) == ("sender", "hello from another process")
