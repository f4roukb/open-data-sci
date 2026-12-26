"""Unit tests for opendatasci.inboxes: every inbox keeps what is written for its
reader until read."""

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter

from opendatasci.inboxes import BaseInbox, MemoryInbox
from opendatasci.inboxes.desktop import DesktopInbox


class _Note(BaseModel):
    text: str


MakeInbox = Callable[[], BaseInbox[_Note]]


@pytest.fixture(params=["memory", "desktop"])
def make_inbox(request: pytest.FixtureRequest, tmp_path: Path) -> MakeInbox:
    """Makes an inbox; a desktop one made again reads the same folder."""
    if request.param == "memory":
        inbox: BaseInbox[_Note] = MemoryInbox()
        return lambda: inbox
    return lambda: DesktopInbox(tmp_path / "inbox", TypeAdapter(_Note))


def _texts(notes: list[_Note]) -> list[str]:
    return [note.text for note in notes]


class TestInbox:
    async def test_reads_what_was_written_oldest_first(self, make_inbox: MakeInbox) -> None:
        inbox = make_inbox()
        for text in ("a", "b", "c"):
            await inbox.write(_Note(text=text))
        assert _texts(await inbox.read()) == ["a", "b", "c"]

    async def test_reads_each_message_once(self, make_inbox: MakeInbox) -> None:
        inbox = make_inbox()
        await inbox.write(_Note(text="a"))
        await inbox.read()
        await inbox.write(_Note(text="b"))
        assert _texts(await inbox.read()) == ["b"]
        assert await inbox.read() == []

    async def test_reading_without_draining_keeps_them_unread(self, make_inbox: MakeInbox) -> None:
        inbox = make_inbox()
        await inbox.write(_Note(text="a"))
        assert _texts(await inbox.read(drain=False)) == ["a"]
        assert _texts(await inbox.read()) == ["a"]

    async def test_an_empty_inbox_reads_nothing(self, make_inbox: MakeInbox) -> None:
        assert await make_inbox().read() == []


class TestDesktopInbox:
    async def test_makes_its_folder_when_first_written(self, tmp_path: Path) -> None:
        inbox = DesktopInbox(tmp_path / "inbox", TypeAdapter(_Note))
        assert await inbox.read() == []
        assert not (tmp_path / "inbox").exists()
        await inbox.write(_Note(text="a"))
        assert (tmp_path / "inbox").is_dir()

    async def test_another_reader_of_the_folder_reads_them(self, tmp_path: Path) -> None:
        # E.g. a later process carrying the session on.
        adapter = TypeAdapter(_Note)
        await DesktopInbox(tmp_path, adapter).write(_Note(text="a"))
        assert _texts(await DesktopInbox(tmp_path, adapter).read()) == ["a"]

    async def test_draining_deletes_their_files(self, tmp_path: Path) -> None:
        inbox = DesktopInbox(tmp_path, TypeAdapter(_Note))
        await inbox.write(_Note(text="a"))
        await inbox.read()
        assert list(tmp_path.iterdir()) == []

    async def test_skips_and_drains_an_unreadable_message(self, tmp_path: Path) -> None:
        inbox = DesktopInbox(tmp_path, TypeAdapter(_Note))
        (tmp_path / "0-broken.json").write_text("not json")
        await inbox.write(_Note(text="a"))
        assert _texts(await inbox.read()) == ["a"]
        assert list(tmp_path.iterdir()) == []

    async def test_ignores_a_message_still_being_written(self, tmp_path: Path) -> None:
        inbox = DesktopInbox(tmp_path, TypeAdapter(_Note))
        (tmp_path / ".1-m.json.x.tmp").write_text('{"text": "half')
        assert await inbox.read() == []
