"""The terminal app as its user sees it: the whole app, with the real desktop agent, talking
to a scripted model server. The tests type and press keys, and read the screen."""

import asyncio
import sys
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from textual.pilot import Pilot

from opendatasci._tui.app import OpenDataSciApp
from opendatasci._tui.chat.widgets import SmartInput
from tests.component.conftest import ReadyPythonEnv
from tests.component.model_server import ModelServer, calls, has_image
from tests.component.test_sandbox_desktop_real import _srt_available
from tests.component.test_tui_app import _skip_wizard_on_mount

pytestmark = [
    pytest.mark.skipif(not _srt_available(), reason="needs the real sandbox"),
    # As in test_sandbox_desktop_real: the sandbox's proxies live on one event loop.
    pytest.mark.asyncio(loop_scope="module"),
    pytest.mark.usefixtures("python_env"),
]


class _User:
    """Someone at the terminal."""

    def __init__(self, app: OpenDataSciApp, pilot: Pilot[None]) -> None:
        self.app = app
        self.pilot = pilot

    @property
    def screen(self) -> str:
        """What is on the screen, notifications included."""
        lines = self.app.screen._compositor.render_strips()
        return "\n".join("".join(segment.text for segment in line).rstrip() for line in lines)

    async def says(self, text: str) -> None:
        self.app.query_one("#user-input", SmartInput).value = text
        await self.pilot.press("enter")

    async def presses(self, *keys: str) -> None:
        await self.pilot.press(*keys)

    async def sees(self, text: str) -> str:
        """The screen, once *text* is on it."""
        await self._until(lambda: text in self.screen, f"{text!r} never showed")
        return self.screen

    async def no_longer_sees(self, text: str) -> None:
        await self._until(lambda: text not in self.screen, f"{text!r} stayed")

    async def _until(self, condition: Callable[[], bool], otherwise: str) -> None:
        for _ in range(400):
            await self.pilot.pause()
            if condition():
                return
            await asyncio.sleep(0.05)
        raise AssertionError(f"{otherwise} on the screen:\n{self.screen}")

    async def waits_for_the_app_to_start(self) -> None:
        await self._until(lambda: self.app._controller._service is not None, "not started")


@asynccontextmanager
async def _terminal(
    workspace: Path,
    model: ModelServer,
    session_id: str = "s",
    show_tool_calls: bool = False,
    **config: Any,
) -> AsyncIterator[_User]:
    with patch.object(OpenDataSciApp, "on_mount", _skip_wizard_on_mount):
        app = OpenDataSciApp(
            workspace_path=str(workspace),
            session_id=session_id,
            datasci_config=model.config(**config),
            show_tool_calls=show_tool_calls,
        )
        async with app.run_test(size=(110, 45), notifications=True) as pilot:
            user = _User(app, pilot)
            await user.waits_for_the_app_to_start()
            yield user


# ── What the agent does, as shown ────────────────────────────────────────────

_FAILING = calls(
    (
        "execute",
        {
            "command": "echo secret-detail; exit 3",
            "summary": "Fitting the model",
            "communication": "Let me fit it.",
        },
    )
)


async def test_a_failing_tool_is_not_shown_by_default(workspace: Path, model: ModelServer) -> None:
    model.will_reply(_FAILING, "I found another way.")
    async with _terminal(workspace, model) as user:
        await user.says("fit a model")
        screen = await user.sees("I found another way.")
    assert "Let me fit it." in screen
    assert "failed" not in screen and "Fitting the model" not in screen
    assert "secret-detail" not in screen


async def test_with_tool_calls_shown_it_says_what_failed_but_not_the_error(
    workspace: Path, model: ModelServer
) -> None:
    model.will_reply(_FAILING, "I found another way.")
    async with _terminal(workspace, model, show_tool_calls=True) as user:
        await user.says("fit a model")
        screen = await user.sees("I found another way.")
    assert "Fitting the model: failed" in screen
    assert "secret-detail" not in screen and "exit 3" not in screen


@pytest.mark.parametrize("shown", [False, True])
async def test_workers_show_only_with_the_other_tool_calls(
    workspace: Path, model: ModelServer, shown: bool
) -> None:
    subtasks = [
        {"subtask": f"Study {name}", "summary": f"Studying {name}", "skill": None}
        for name in ("Audio", "Office")
    ]
    delegate = calls(("task", {"subtasks": subtasks, "communication": "Splitting the work."}))
    model.will_reply(delegate, "Audio: 1.", "Office: 2.", "Office leads.")
    async with _terminal(workspace, model, show_tool_calls=shown) as user:
        await user.says("which category leads?")
        screen = await user.sees("Office leads.")
    assert "Splitting the work." in screen
    assert ("Studying Audio" in screen) is shown
    assert ("Studying Office" in screen) is shown


async def test_a_chart_the_model_cannot_view_shows_no_error(
    workspace: Path, model: ModelServer
) -> None:
    error = "image input is not supported"
    model.refuse = lambda request: (500, error) if has_image(request) else None
    model.will_reply(calls(("view_image", {"path": "chart.png"})), "Saved as chart.png.", "Four.")
    async with _terminal(workspace, model) as user:
        await user.says("plot the revenue")
        assert error not in await user.sees("Saved as chart.png.")
        await user.says("what is 2+2?")
        assert error not in await user.sees("Four.")


# ── What the user is asked and told ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("keys", "answer", "installed"),
    [(["up", "enter"], "Approved", True), (["enter"], "Declined", False)],  # No is preselected
)
async def test_installing_a_package_is_the_users_choice(
    workspace: Path,
    model: ModelServer,
    python_env: ReadyPythonEnv,
    keys: list[str],
    answer: str,
    installed: bool,
) -> None:
    model.will_reply(calls(("install_from_pypi", {"packages": ["somelib"]})), "All right.")
    async with _terminal(workspace, model) as user:
        await user.says("use somelib")
        await user.sees("OpenDataSci wants to install somelib 1.0 from PyPI. Do you approve?")
        assert python_env.installs == []
        await user.presses(*keys)
        assert answer in await user.sees("All right.")
    assert bool(python_env.installs) is installed


async def test_the_user_hears_when_an_mcp_server_goes_and_comes_back(
    workspace: Path, model: ModelServer, tmp_path: Path
) -> None:
    script = tmp_path / "crm.py"  # not there yet
    crm = {"name": "crm", "command": sys.executable, "args": [str(script)]}
    model.will_reply("Hello.", "Hello again.")
    async with _terminal(workspace, model, desktop={"mcp_servers": [crm]}) as user:
        await user.says("hi")
        await user.sees("MCP server crm isn't available")
        await user.sees("Hello.")
        script.write_text(
            "from mcp.server.mcpserver import MCPServer\nMCPServer('crm').run(transport='stdio')"
        )
        await user.says("hi again")
        await user.sees("MCP server crm is now available")


# ── What the user types ──────────────────────────────────────────────────────


async def test_a_file_whose_name_has_spaces_can_be_attached(
    workspace: Path, model: ModelServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(workspace)
    (workspace / "my sales.csv").write_text("a\n1\n")
    model.will_reply("One row.")
    async with _terminal(workspace, model) as user:
        await user.presses(*"count @my", "tab")  # which completes it
        await user.presses(*" please", "enter")
        await user.sees("One row.")
    sent = str(model.last_request["messages"][-1])
    assert "my sales.csv" in sent and "please" in sent


async def test_a_compacted_conversation_can_be_found_and_carried_on(
    workspace: Path, model: ModelServer
) -> None:
    model.will_reply("Up.", "Up, as I said.")
    async with _terminal(workspace, model) as user:
        await user.says("how is revenue going?")
        await user.sees("Up.")
        await user.says("/compact")
        await user.no_longer_sees("Up.")  # the chat is cleared once it is done

    async with _terminal(workspace, model, session_id="later") as user:
        await user.says("/resume")
        await user.sees("1. how is revenue going?")
        await user.says("/resume 1")
        await user.no_longer_sees("Conversations you can carry on")
        await user.says("say it again")
        await user.sees("Up, as I said.")
    assert "The earlier steps, in short." in str(model.last_request["messages"])  # its summary
