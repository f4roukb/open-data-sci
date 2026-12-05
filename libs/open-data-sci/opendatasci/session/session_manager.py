"""Session managers: map a session to its conversation threads.

A :class:`~opendatasci.session.threads.SessionThread` identifies one conversation in
the graph checkpointer.  Clearing the conversation creates a new thread,
abandoning the old one, so no checkpointed state survives.  Keeping the
session → threads mapping out of the :class:`~opendatasci.agents.agents.Agent`
keeps the agent itself stateless about thread identity: a cloud deployment
can supply a :class:`BaseSessionManager` backed by shared storage and run the
agent in a stateless microservice.
"""

import fcntl
import json
import logging
import os
import tempfile
import uuid
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opendatasci.context.local import OPENDATASCI_DIRNAME
from opendatasci.session.threads import SessionThread

logger = logging.getLogger(__name__)

_SESSION_FILE = "session.json"


class BaseSessionManager(ABC):
    """Tracks the conversation threads of a single session."""

    @abstractmethod
    async def get_or_create_thread(self) -> uuid.UUID:
        """Return the session's current thread, creating the first one if needed."""
        ...

    @abstractmethod
    async def create_thread(self) -> uuid.UUID:
        """Create a new thread for the session and make it current."""
        ...

    @abstractmethod
    async def get_current_thread(self) -> uuid.UUID:
        """Return the session's current thread.

        Raises:
            LookupError: if the session has no threads yet.
        """
        ...


class LocalSessionManager(BaseSessionManager):
    """File-backed session manager for single-process local runs.

    Persists every session's state to ``.opendatasci/session.json`` in the
    workspace, as a mapping of session id to::

        {
            "created_at": "<iso8601>",
            "last_updated_at": "<iso8601>",
            "threads": [{"thread_id": "<uuid>", "created_at": "<iso8601>"}, ...]
        }

    ``created_at`` is stamped when the session entry is first written and
    ``last_updated_at`` on every write.  The file is read on every lookup and
    rewritten on every thread creation, so no thread state is held in memory.
    Several processes (e.g. two TUIs in one workspace) may share the file:
    each update holds an exclusive lock on ``session.json.lock`` and replaces
    the file atomically, so no update is lost and readers never see a
    partial write.

    Args:
        workspace_path: Root directory of the active workspace.
        session_id: Identifier of the session whose threads are managed.
    """

    def __init__(self, workspace_path: Path, session_id: str) -> None:
        self._session_id = session_id
        self._session_file = workspace_path / OPENDATASCI_DIRNAME / _SESSION_FILE

    async def get_or_create_thread(self) -> uuid.UUID:
        try:
            return await self.get_current_thread()
        except LookupError:
            return await self.create_thread()

    async def create_thread(self) -> uuid.UUID:
        now = datetime.now(timezone.utc)
        thread = SessionThread(thread_id=uuid.uuid4(), created_at=now)
        with self._locked():
            sessions = self._load()
            session = sessions.setdefault(self._session_id, {})
            session.setdefault("created_at", now.isoformat())
            session["last_updated_at"] = now.isoformat()
            session.setdefault("threads", []).append(thread.model_dump(mode="json"))
            self._save(sessions)
        return thread.thread_id

    async def get_current_thread(self) -> uuid.UUID:
        threads = self._load().get(self._session_id, {}).get("threads", [])
        if not threads:
            raise LookupError(f"Session {self._session_id!r} has no threads yet")
        return SessionThread.model_validate(threads[-1]).thread_id

    def _load(self) -> dict[str, Any]:
        if not self._session_file.exists():
            return {}
        try:
            data = json.loads(self._session_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Could not read session file: %s", self._session_file, exc_info=True)
            return {}
        return data if isinstance(data, dict) else {}

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold an exclusive, cross-process lock for a read-modify-write."""
        self._session_file.parent.mkdir(parents=True, exist_ok=True)
        lock_file = self._session_file.with_name(_SESSION_FILE + ".lock")
        with open(lock_file, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _save(self, sessions: dict[str, Any]) -> None:
        directory = self._session_file.parent
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".session-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(sessions, f, indent=2)
            os.replace(tmp, self._session_file)
        except BaseException:
            os.unlink(tmp)
            raise
