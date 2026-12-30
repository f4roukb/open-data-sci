"""Screenshots on Linux through xdg-desktop-portal, the one way a Wayland desktop
lets apps capture the screen (X11 desktops run it too).

The portal answers a call with a request object, and later sends that object's
``Response`` signal with the screenshot. The request's path is known in advance
from the caller's bus name and a token of its own, so the signal is subscribed
to before the call and can't be missed.
"""

import asyncio
from uuid import uuid4

from jeepney import DBusAddress, MatchRule, message_bus, new_method_call
from jeepney.io.asyncio import DBusRouter, Proxy, open_dbus_router
from jeepney.wrappers import DBusErrorResponse, unwrap_msg

from opendatasci.computer_use.base import ComputerUseError

_SCREENSHOT = DBusAddress(
    "/org/freedesktop/portal/desktop",
    bus_name="org.freedesktop.portal.Desktop",
    interface="org.freedesktop.portal.Screenshot",
)
_REQUEST_PATH = "/org/freedesktop/portal/desktop/request/{sender}/{token}"
# The desktop may first ask the user to allow screenshots.
_TIMEOUT_SECONDS = 120.0
_CANCELLED = 1


async def portal_screenshot(timeout: float = _TIMEOUT_SECONDS) -> str:
    """Capture the whole screen without a dialog; return the screenshot's ``file://`` URI.

    Raises:
        ComputerUseError: If there is no portal, or the user declined, or no
            screenshot came within *timeout* seconds.
    """
    try:
        async with open_dbus_router() as router:
            return await _screenshot(router, timeout)
    except (KeyError, OSError) as exc:
        raise ComputerUseError("No D-Bus session to ask for a screenshot.") from exc
    except DBusErrorResponse as exc:
        raise ComputerUseError(f"The desktop can't take screenshots: {exc}") from exc


async def _screenshot(router: DBusRouter, timeout: float) -> str:
    token = f"opendatasci_{uuid4().hex}"
    sender = router.unique_name.removeprefix(":").replace(".", "_")
    response_rule = MatchRule(
        type="signal",
        interface="org.freedesktop.portal.Request",
        member="Response",
        path=_REQUEST_PATH.format(sender=sender, token=token),
    )
    await Proxy(message_bus, router).AddMatch(response_rule)
    with router.filter(response_rule) as responses:
        options = {"handle_token": ("s", token), "interactive": ("b", False)}
        call = new_method_call(_SCREENSHOT, "Screenshot", "sa{sv}", ("", options))
        unwrap_msg(await router.send_and_get_reply(call))
        try:
            response = await asyncio.wait_for(responses.get(), timeout)
        except TimeoutError as exc:
            raise ComputerUseError(f"No screenshot came within {timeout:g} seconds.") from exc
    code, results = response.body
    if code == _CANCELLED:
        raise ComputerUseError("The screenshot was cancelled on the computer.")
    if code != 0 or "uri" not in results:
        raise ComputerUseError("The desktop failed to take the screenshot.")
    uri: str = results["uri"][1]
    return uri
