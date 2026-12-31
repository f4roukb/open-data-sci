"""The desktop agent's conversations, saved on disk so that a later desktop
session of the same workspace can resume one.

Each conversation is saved in its session's temporary folder (see
:func:`~opendatasci._utils.fs_utils.session_temp_dir`), in ``state/checkpoints/``:
a SQLite database (``<session_id>.sqlite``), and the workspace it is about
(``<session_id>.json``). An agent of the same session, in any process, carries
it on from there.
"""

import getpass
import json
import logging
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from opendatasci._utils.fs_utils import session_temp_dir, sessions_temp_dirs
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.agents.states import STATE_TYPES
from opendatasci.memory.chat_memory import first_user_message

__all__ = [
    "DesktopConversation",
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
    return session_temp_dir(session_id) / CHECKPOINTS_DIR


def open_desktop_checkpointer(
    workspace_dir: Path, session_id: str
) -> AbstractAsyncContextManager[AsyncSqliteSaver]:
    """The checkpointer that saves a desktop conversation where
    :func:`list_desktop_conversations` finds it, for an :class:`Agent` you wire
    yourself: pass it as *checkpointer*, which opens and closes it.

    Args:
        workspace_dir: The workspace's :attr:`~DesktopWorkspace.local_directory`.
        session_id: The agent's session.
    """
    folder = _checkpoints_dir(session_id)
    folder.mkdir(parents=True, exist_ok=True)
    info = {"workspace": str(workspace_dir)}
    (folder / f"{session_id}.json").write_text(json.dumps(info), encoding="utf-8")
    return _open_saver(folder / f"{session_id}.sqlite")


@asynccontextmanager
async def _open_saver(database: Path) -> AsyncIterator[AsyncSqliteSaver]:
    async with AsyncSqliteSaver.from_conn_string(str(database)) as saver:
        saver.serde = JsonPlusSerializer(allowed_msgpack_modules=STATE_TYPES)
        yield saver


async def _read_conversation(info_path: Path) -> DesktopConversation | None:
    """The conversation described by *info_path*, or ``None`` if it is empty."""
    database = info_path.with_suffix(".sqlite")
    if not database.is_file():
        return None
    async with _open_saver(database) as saver:
        latest = None
        async for checkpoint in saver.alist(None, limit=1):
            latest = checkpoint
    if latest is None:
        return None
    values = latest.checkpoint["channel_values"]
    compaction = values.get("chat_history_compaction")
    first_message = first_user_message(
        compaction, values.get("turn_summaries") or [], values.get("messages") or []
    )
    if not first_message and compaction is None:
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
    """The conversations about a workspace saved on this machine, newest first,
    without the empty ones.

    Args:
        workspace_dir: The workspace's :attr:`~DesktopWorkspace.local_directory`:
            an absolute path, as the conversations are saved under it.
        current_session_id: A session to leave out, e.g. the one running.
    """
    current = (
        _checkpoints_dir(current_session_id) / f"{current_session_id}.json"
        if current_session_id
        else None
    )
    conversations = []
    info_paths = (
        p for folder in sessions_temp_dirs() for p in (folder / CHECKPOINTS_DIR).glob("*.json")
    )
    for info_path in info_paths:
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
