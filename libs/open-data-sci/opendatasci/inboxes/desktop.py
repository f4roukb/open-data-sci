"""An inbox kept in a folder on this machine."""

import asyncio
import logging
import time
import uuid
from pathlib import Path
from typing import override

from pydantic import TypeAdapter, ValidationError

from opendatasci._utils.fs_utils import atomic_write
from opendatasci.inboxes.base import BaseInbox

__all__ = ["DesktopInbox"]

logger = logging.getLogger(__name__)


class DesktopInbox[Message](BaseInbox[Message]):
    """An inbox in a folder on this machine, which outlives the process.

    Each message is a JSON file, deleted when it is read.

    Args:
        folder: Where the messages are kept, created when the first is written.
        adapter: How a message is saved and read back (e.g.
            ``TypeAdapter(BackgroundTaskUpdate)``).
    """

    def __init__(self, folder: Path, adapter: TypeAdapter[Message]) -> None:
        self._folder = folder
        self._adapter = adapter

    @override
    async def write(self, message: Message) -> None:
        name = f"{time.time_ns():020d}-{uuid.uuid4().hex}.json"
        await asyncio.to_thread(atomic_write, self._folder / name, self._adapter.dump_json(message))

    @override
    async def read(self, drain: bool = True) -> list[Message]:
        return await asyncio.to_thread(self._read, drain)

    def _read(self, drain: bool) -> list[Message]:
        messages = []
        for path in sorted(self._folder.glob("[!.]*.json")):
            try:
                messages.append(self._adapter.validate_json(path.read_bytes()))
            except (OSError, ValidationError):
                logger.warning("Skipping unreadable inbox message %s", path, exc_info=True)
            if drain:
                path.unlink(missing_ok=True)
        return messages
