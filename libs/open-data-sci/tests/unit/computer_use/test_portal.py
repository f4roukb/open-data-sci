"""Unit tests for opendatasci.computer_use._portal: screenshots through xdg-desktop-portal,
against a fake D-Bus router that answers like the portal."""

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from jeepney import DBusAddress, Message, MessageType, new_error, new_method_return, new_signal
from jeepney.bus_messages import MatchRule
from jeepney.low_level import HeaderFields

from opendatasci.computer_use import ComputerUseError
from opendatasci.computer_use._portal import portal_screenshot

_URI = "file:///home/me/Pictures/Screenshot.png"


class _FakeRouter:
    """The session bus as the portal answers it: replies to every call and, unless
    *silent*, sends the screenshot's ``Response`` on the request's object path."""

    unique_name = ":1.42"

    def __init__(
        self,
        code: int = 0,
        results: dict[str, Any] | None = None,
        *,
        silent: bool = False,
        error: bool = False,
    ) -> None:
        self.code = code
        self.results = {"uri": ("s", _URI)} if results is None else results
        self.silent = silent
        self.error = error
        self.calls: list[Message] = []
        self._filters: list[tuple[MatchRule, asyncio.Queue[Message]]] = []

    async def send_and_get_reply(self, message: Message) -> Message:
        self.calls.append(message)
        if message.header.fields.get(HeaderFields.member) != "Screenshot":
            return new_method_return(message)
        if self.error:
            return new_error(
                message, "org.freedesktop.DBus.Error.ServiceUnknown", "s", ("no portal",)
            )
        token = message.body[1]["handle_token"][1]
        path = f"/org/freedesktop/portal/desktop/request/1_42/{token}"
        if not self.silent:
            response = new_signal(
                DBusAddress(path, interface="org.freedesktop.portal.Request"),
                "Response",
                "ua{sv}",
                (self.code, self.results),
            )
            for rule, queue in self._filters:
                if rule.matches(response):
                    queue.put_nowait(response)
        return new_method_return(message, "o", (path,))

    @contextmanager
    def filter(self, rule: MatchRule) -> Iterator[asyncio.Queue[Message]]:
        queue: asyncio.Queue[Message] = asyncio.Queue()
        self._filters.append((rule, queue))
        yield queue


def _connected(router: _FakeRouter) -> Any:
    @asynccontextmanager
    async def open_router() -> AsyncIterator[_FakeRouter]:
        yield router

    return patch("opendatasci.computer_use._portal.open_dbus_router", new=open_router)


class TestPortalScreenshot:
    async def test_returns_the_screenshots_uri(self) -> None:
        router = _FakeRouter()
        with _connected(router):
            assert await portal_screenshot() == _URI

    async def test_asks_the_portal_for_the_screen_without_a_dialog(self) -> None:
        router = _FakeRouter()
        with _connected(router):
            await portal_screenshot()
        call = next(
            m for m in router.calls if m.header.fields.get(HeaderFields.member) == "Screenshot"
        )
        assert call.header.message_type is MessageType.method_call
        parent_window, options = call.body
        assert parent_window == ""
        assert options["interactive"] == ("b", False)

    async def test_the_user_cancelled(self) -> None:
        with _connected(_FakeRouter(code=1)), pytest.raises(ComputerUseError, match="cancel"):
            await portal_screenshot()

    async def test_the_portal_failed(self) -> None:
        with _connected(_FakeRouter(code=2)), pytest.raises(ComputerUseError):
            await portal_screenshot()

    async def test_no_screenshot_in_the_response(self) -> None:
        with _connected(_FakeRouter(results={})), pytest.raises(ComputerUseError):
            await portal_screenshot()

    async def test_no_response_in_time(self) -> None:
        with _connected(_FakeRouter(silent=True)), pytest.raises(ComputerUseError):
            await portal_screenshot(timeout=0.01)

    async def test_no_portal(self) -> None:
        with _connected(_FakeRouter(error=True)), pytest.raises(ComputerUseError):
            await portal_screenshot()

    async def test_no_session_bus(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
        with pytest.raises(ComputerUseError, match="D-Bus"):
            await portal_screenshot()
