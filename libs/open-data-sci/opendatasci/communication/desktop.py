"""File-based messaging between agents running on this machine."""

import asyncio
import os
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import override

from pydantic import BaseModel, ConfigDict

from opendatasci._utils.datetime_utils import datetime_now
from opendatasci._utils.fs_utils import (
    AGENT_MESSAGING_DIR,
    atomic_write,
    opendatasci_temp_dir,
)
from opendatasci.communication.base import (
    AgentInfo,
    AgentType,
    BaseCrossSessionCommunicationManager,
    InterAgentMessage,
)

__all__ = ["DesktopCrossSessionCommunicationManager", "agent_messaging_dir"]

_PRESENCE_FILE = "presence.json"
_INBOX_DIRNAME = "inbox"


def agent_messaging_dir() -> Path:
    """Where running agents announce themselves and receive messages. Created if missing."""
    path = opendatasci_temp_dir() / AGENT_MESSAGING_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


class _Presence(BaseModel):
    """What ``presence.json`` says of a running agent. Unknown fields are
    ignored, so agents of different versions see each other."""

    model_config = ConfigDict(frozen=True)

    pid: int
    workspace: str
    agent_type: AgentType = AgentType.AGENT
    started_at: datetime


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class DesktopCrossSessionCommunicationManager(BaseCrossSessionCommunicationManager):
    """Agents on this machine sharing a workspace, through files.

    The files are temporary, so they live in the system temp directory
    (:func:`agent_messaging_dir`), not in the workspace: each running agent has
    ``<tmp>/opendatasci-<uid>/cross_session/messaging/<agent_id>/`` with a ``presence.json``
    (process ID, workspace, type and start time) and an ``inbox/``. Senders
    write each message atomically into the recipient's inbox as
    ``<timestamp_ns>-<message_id>.json``; only the recipient reads and removes
    them. Only agents working in the same workspace see each other. An agent
    whose process is gone is not listed, and its folder is removed when found.
    """

    def __init__(self, workspace_path: Path) -> None:
        self._workspace_path = Path(workspace_path).resolve()
        self._agents_dir = agent_messaging_dir()
        self._agent_id: str | None = None
        self._agent_type = AgentType.AGENT

    @property
    @override
    def agent_id(self) -> str:
        if self._agent_id is None:
            raise RuntimeError("Not bound to an agent: use for_agent() first.")
        return self._agent_id

    @override
    def for_agent(
        self, agent_id: str, agent_type: AgentType = AgentType.AGENT
    ) -> "DesktopCrossSessionCommunicationManager":
        bound = DesktopCrossSessionCommunicationManager(self._workspace_path)
        bound._agent_id = agent_id
        bound._agent_type = agent_type
        return bound

    @property
    def _own_dir(self) -> Path:
        return self._agents_dir / self.agent_id

    @property
    def _inbox(self) -> Path:
        return self._own_dir / _INBOX_DIRNAME

    @override
    async def start(self) -> None:
        await asyncio.to_thread(self._start)

    def _start(self) -> None:
        self._inbox.mkdir(parents=True, exist_ok=True)
        presence = _Presence(
            pid=os.getpid(),
            workspace=str(self._workspace_path),
            agent_type=self._agent_type,
            started_at=datetime_now(),
        )
        atomic_write(self._own_dir / _PRESENCE_FILE, presence.model_dump_json().encode("utf-8"))

    @override
    async def stop(self) -> None:
        await asyncio.to_thread(shutil.rmtree, self._own_dir, ignore_errors=True)

    @override
    async def list_agents(self) -> list[AgentInfo]:
        return await asyncio.to_thread(self._list_agents)

    @override
    async def send(self, content: str, *, agent_id: str | None) -> list[str]:
        if agent_id == self.agent_id:
            raise ValueError("An agent cannot message itself.")
        running = [info.agent_id for info in await self.list_agents()]
        if agent_id is not None and agent_id not in running:
            raise LookupError(f"No running agent with ID '{agent_id}'.")
        recipients = [agent_id] if agent_id is not None else running
        message = InterAgentMessage(
            message_id=uuid.uuid4().hex,
            sender_id=self.agent_id,
            content=content,
            sent_at=datetime_now(),
        )
        return await asyncio.to_thread(self._deliver, message, recipients)

    def _deliver(self, message: InterAgentMessage, recipients: list[str]) -> list[str]:
        """Put *message* in each recipient's inbox; return those it reached."""
        data = message.model_dump_json().encode("utf-8")
        delivered = []
        for recipient in recipients:
            inbox = self._agents_dir / recipient / _INBOX_DIRNAME
            try:
                atomic_write(inbox / f"{time.time_ns():020d}-{message.message_id}.json", data)
            except FileNotFoundError:  # the recipient stopped meanwhile
                continue
            delivered.append(recipient)
        return delivered

    @override
    async def receive(self) -> list[InterAgentMessage]:
        return await asyncio.to_thread(self._receive)

    def _receive(self) -> list[InterAgentMessage]:
        messages = []
        for path in self._pending():
            messages.append(InterAgentMessage.model_validate_json(path.read_bytes()))
            path.unlink()
        return messages

    @override
    async def has_messages(self) -> bool:
        return bool(await asyncio.to_thread(self._pending))

    def _pending(self) -> list[Path]:
        if not self._inbox.is_dir():
            return []
        return sorted(p for p in self._inbox.iterdir() if not p.name.startswith("."))

    def _list_agents(self) -> list[AgentInfo]:
        if not self._agents_dir.is_dir():
            return []
        agents = []
        for folder in sorted(self._agents_dir.iterdir()):
            if folder.name == self.agent_id:
                continue
            try:
                presence = _Presence.model_validate_json((folder / _PRESENCE_FILE).read_bytes())
            except (OSError, ValueError):
                continue  # starting up, or not an agent folder
            if not _is_running(presence.pid):
                shutil.rmtree(folder, ignore_errors=True)
                continue
            if presence.workspace != str(self._workspace_path):
                continue  # an agent working in another workspace
            agents.append(
                AgentInfo(
                    agent_id=folder.name,
                    agent_type=presence.agent_type,
                    started_at=presence.started_at,
                )
            )
        return agents
