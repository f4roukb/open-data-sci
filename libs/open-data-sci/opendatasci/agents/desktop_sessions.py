"""The desktop agent's conversations, saved on disk so that a later desktop
session of the same workspace can resume one.

Each conversation is saved in its session's temporary folder (see
:func:`~opendatasci._utils.fs_utils.session_temp_dir`), in ``state/checkpoints/``:
a SQLite database (``<session_id>.sqlite``), and the workspace it is about
(``<session_id>.json``). Resuming a conversation copies it into a folder of the
resuming process, so every process writes only to its own.
"""

import asyncio
import getpass
import json
import logging
import sqlite3
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from opendatasci._utils.fs_utils import session_temp_dir, sessions_temp_dir
from opendatasci._utils.message_utils import get_message_text_content
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel

__all__ = [
    "DesktopConversation",
    "import_desktop_conversation",
    "list_desktop_conversations",
    "open_desktop_checkpointer",
]

logger = logging.getLogger(__name__)

CHECKPOINTS_DIR = Path("state") / "checkpoints"


class DesktopConversation(FrozenStrictBaseModel):
    """A conversation saved by a desktop session on this machine.

    Attributes:
        session_id: Its session: an agent of this session carries it on.
        database: Where it is saved.
        updated_at: When it last changed.
        first_message: What it started with, to recognize it.
    """

    session_id: str
    database: Path
    updated_at: datetime
    first_message: str


def desktop_tenant_id() -> str:
    """The desktop's single tenant: the OS user, or ``"desktop"`` when unknown."""
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return "desktop"


def _checkpoints_dir(session_id: str) -> Path:
    return session_temp_dir(desktop_tenant_id(), session_id) / CHECKPOINTS_DIR


def open_desktop_checkpointer(
    workspace_dir: Path, session_id: str
) -> AbstractAsyncContextManager[AsyncSqliteSaver]:
    """The checkpointer of session *session_id* about *workspace_dir*, in the
    session's temp folder: opened and closed as an async context manager."""
    folder = _checkpoints_dir(session_id)
    folder.mkdir(parents=True, exist_ok=True)
    info = {"workspace": str(workspace_dir)}
    (folder / f"{session_id}.json").write_text(json.dumps(info), encoding="utf-8")
    return AsyncSqliteSaver.from_conn_string(str(folder / f"{session_id}.sqlite"))


def _first_message(values: dict[str, Any]) -> str:
    summaries = values.get("turn_summaries") or []
    if summaries:
        return str(summaries[0].user_message)
    messages = values.get("messages") or []
    if messages:
        return get_message_text_content(messages[0])
    return ""


async def _read_conversation(info_path: Path) -> DesktopConversation | None:
    """The conversation described by *info_path*, or ``None`` if it is empty."""
    database = info_path.with_suffix(".sqlite")
    if not database.is_file():
        return None
    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        latest = None
        async for checkpoint in saver.alist(None, limit=1):
            latest = checkpoint
    if latest is None:
        return None
    values = latest.checkpoint["channel_values"]
    first_message = _first_message(values)
    if not first_message and values.get("chat_history_compaction") is None:
        return None
    return DesktopConversation(
        session_id=info_path.stem,
        database=database,
        updated_at=datetime.fromisoformat(latest.checkpoint["ts"]),
        first_message=first_message,
    )


async def list_desktop_conversations(
    workspace_dir: Path, *, current_session_id: str | None = None
) -> list[DesktopConversation]:
    """The conversations about *workspace_dir* saved by desktop sessions on this
    machine, newest first, but the current one (*current_session_id*, saved by
    this desktop session) and empty ones."""
    current = (
        _checkpoints_dir(current_session_id) / f"{current_session_id}.json"
        if current_session_id
        else None
    )
    pattern = f"*/{CHECKPOINTS_DIR.as_posix()}/*.json"
    conversations = []
    for info_path in sessions_temp_dir().glob(pattern):
        if current is not None and info_path == current:
            continue
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            if info.get("workspace") != str(workspace_dir):
                continue
            conversation = await _read_conversation(info_path)
        except Exception:
            logger.debug("Skipping unreadable conversation %s", info_path, exc_info=True)
            continue
        if conversation is not None:
            conversations.append(conversation)
    return sorted(conversations, key=lambda c: c.updated_at, reverse=True)


def _copy_database(source: Path, target: Path) -> None:
    # SQLite's backup, not a file copy: consistent while another session writes.
    with sqlite3.connect(source) as src, sqlite3.connect(target) as dst:
        src.backup(dst)
    src.close()
    dst.close()


async def import_desktop_conversation(conversation: DesktopConversation) -> None:
    """Copy *conversation* into this desktop session, to carry it on with an
    agent of its session; the original stays as it is."""
    folder = _checkpoints_dir(conversation.session_id)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{conversation.session_id}.sqlite"
    if target == conversation.database:
        return
    await asyncio.to_thread(_copy_database, conversation.database, target)
    info = conversation.database.with_suffix(".json").read_text(encoding="utf-8")
    (folder / f"{conversation.session_id}.json").write_text(info, encoding="utf-8")
