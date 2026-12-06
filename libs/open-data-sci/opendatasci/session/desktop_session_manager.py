"""File-backed session manager for desktop runs."""

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opendatasci._utils.fs_utils import atomic_write, locked
from opendatasci.session.base import BaseSessionManager
from opendatasci.session.threads import SessionThread
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

logger = logging.getLogger(__name__)

_SESSION_FILE = "session.json"


class DesktopSessionManager(BaseSessionManager):
    """File-backed session manager for desktop runs.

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

    async def create_thread(self) -> uuid.UUID:
        now = datetime.now(timezone.utc)
        thread = SessionThread(thread_id=uuid.uuid4(), created_at=now)
        with locked(self._session_file.with_name(_SESSION_FILE + ".lock")):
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

    def _save(self, sessions: dict[str, Any]) -> None:
        atomic_write(self._session_file, json.dumps(sessions, indent=2).encode("utf-8"))
