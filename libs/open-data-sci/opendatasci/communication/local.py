"""File-based messaging between agents running on this machine."""

import asyncio
import json
import os
import shutil
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, override

from opendatasci._utils.datetime_utils import datetime_now
from opendatasci.communication.base import (
    AgentInfo,
    BaseCrossSessionCommunicationManager,
    InterAgentMessage,
)
from opendatasci.context.local import OPENDATASCI_DIRNAME

_AGENTS_DIRNAME = "agents"
_PRESENCE_FILE = "presence.json"
_INBOX_DIRNAME = "inbox"


def _write_atomically(path: Path, data: dict[str, Any]) -> None:
    # Dot-prefixed temporary names are ignored by readers until the rename.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class LocalCrossSessionCommunicationManager(BaseCrossSessionCommunicationManager):
    """Agents on this machine sharing a workspace, through files.

    Each running agent owns ``.opendatasci/agents/<agent_id>/``: a
    ``presence.json`` with its process ID and an ``inbox/`` of message files.
    Senders write each message atomically into the recipient's inbox; only
    the recipient reads and removes them. An agent whose process is gone is
    not listed, and its folder is removed when found.
    """

    def __init__(self, workspace_path: Path, agent_id: str) -> None:
        self._workspace_path = Path(workspace_path)
        self._agent_id = agent_id
        self._agents_dir = Path(workspace_path) / OPENDATASCI_DIRNAME / _AGENTS_DIRNAME
        self._own_dir = self._agents_dir / agent_id
        self._inbox = self._own_dir / _INBOX_DIRNAME

    @property
    @override
    def agent_id(self) -> str:
        return self._agent_id

    @override
    def for_agent(self, agent_id: str) -> "LocalCrossSessionCommunicationManager":
        return LocalCrossSessionCommunicationManager(self._workspace_path, agent_id)

    @override
    async def start(self) -> None:
        self._inbox.mkdir(parents=True, exist_ok=True)
        _write_atomically(
            self._own_dir / _PRESENCE_FILE,
            {"pid": os.getpid(), "started_at": datetime_now().isoformat()},
        )

    @override
    async def stop(self) -> None:
        shutil.rmtree(self._own_dir, ignore_errors=True)

    @override
    async def list_agents(self) -> list[AgentInfo]:
        return await asyncio.to_thread(self._list_agents)

    @override
    async def send(self, content: str, *, agent_id: str | None) -> list[str]:
        if agent_id == self._agent_id:
            raise ValueError("An agent cannot message itself.")
        running = [info.agent_id for info in await self.list_agents()]
        if agent_id is not None and agent_id not in running:
            raise LookupError(f"No running agent with ID '{agent_id}'.")
        recipients = [agent_id] if agent_id is not None else running
        message = {
            "sender_id": self._agent_id,
            "content": content,
            "sent_at": datetime_now().isoformat(),
        }
        delivered = []
        for recipient in recipients:
            inbox = self._agents_dir / recipient / _INBOX_DIRNAME
            try:
                _write_atomically(inbox / f"{time.time_ns():020d}-{uuid.uuid4().hex}.json", message)
            except FileNotFoundError:  # the recipient stopped meanwhile
                continue
            delivered.append(recipient)
        return delivered

    @override
    async def receive(self) -> list[InterAgentMessage]:
        messages = []
        for path in self._pending():
            data = json.loads(path.read_text(encoding="utf-8"))
            path.unlink()
            messages.append(
                InterAgentMessage(
                    sender_id=data["sender_id"],
                    content=data["content"],
                    sent_at=datetime.fromisoformat(data["sent_at"]),
                )
            )
        return messages

    @override
    def has_messages(self) -> bool:
        return bool(self._pending())

    def _pending(self) -> list[Path]:
        if not self._inbox.is_dir():
            return []
        return sorted(p for p in self._inbox.iterdir() if not p.name.startswith("."))

    def _list_agents(self) -> list[AgentInfo]:
        if not self._agents_dir.is_dir():
            return []
        agents = []
        for folder in sorted(self._agents_dir.iterdir()):
            if folder.name == self._agent_id:
                continue
            try:
                presence = json.loads((folder / _PRESENCE_FILE).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue  # starting up, or not an agent folder
            if not _is_running(presence["pid"]):
                shutil.rmtree(folder, ignore_errors=True)
                continue
            agents.append(
                AgentInfo(
                    agent_id=folder.name,
                    started_at=datetime.fromisoformat(presence["started_at"]),
                )
            )
        return agents
