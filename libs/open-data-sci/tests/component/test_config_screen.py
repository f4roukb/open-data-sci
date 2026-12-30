"""Component tests for ConfigScreen (/config), driven through Textual's pilot.

On/off rows flip on Enter. Typed values and multi-value rows are edited in
their row: Enter sets the value, Escape puts the original back. Nothing is
applied until the panel is left and the user picks "Save changes".
"""

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from textual.app import App
from textual.pilot import Pilot
from textual.screen import Screen
from textual.widgets import Input, ListItem, OptionList, Static

from opendatasci._tui.config.config_tree import (
    ConfigLeaf,
    ConfigNode,
    ConfigOption,
    build_skills_leaf,
)
from opendatasci._tui.screens.config_screen import ConfigScreen
from opendatasci._tui.style import theme
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.entities.modes import AgentMode
from opendatasci.entities.providers import ModelListUnavailableError


class Host(App[None]):
    """Hosts the panel, with the $ods-* CSS variables the real app exposes."""

    def __init__(self, screen: Screen) -> None:
        super().__init__()
        self._first_screen = screen

    def get_css_variables(self) -> dict[str, str]:
        variables = super().get_css_variables()
        variables.update({f"ods-{key.replace('_', '-')}": v for key, v in theme.active.items()})
        return variables

    def on_mount(self) -> None:
        self.push_screen(self._first_screen)


def _positive(value: str) -> str | None:
    return None if value.isdigit() and int(value) > 0 else "Enter a whole number"


_ON_OFF = [ConfigOption("on", "On"), ConfigOption("off", "Off")]
_TREE = ConfigNode(
    key="root",
    label="Configure",
    children=[
        ConfigNode(
            key="general",
            label="General",
            children=[
                ConfigNode(key="look", label="Look", header=True),
                ConfigNode(
                    key="tips",
                    label="Tips",
                    leaf=ConfigLeaf(field="tips", static_options=_ON_OFF, kind="toggle"),
                ),
                ConfigNode(
                    key="theme",
                    label="Theme",
                    leaf=ConfigLeaf(
                        field="theme",
                        static_options=[
                            ConfigOption("dark", "dark"),
                            ConfigOption("light", "light"),
                        ],
                    ),
                ),
                ConfigNode(
                    key="timeout",
                    label="Timeout",
                    leaf=ConfigLeaf(field="timeout", validate=_positive),
                ),
                ConfigNode(
                    key="api_key", label="API key", leaf=ConfigLeaf(field="api_key", secret=True)
                ),
            ],
        ),
        ConfigNode(
            key="tools",
            label="Tools",
            children=[
                ConfigNode(
                    key="execute",
                    label="execute",
                    description="Run Python code in the sandbox.",
                    children=[
                        ConfigNode(
                            key="enabled",
                            label="Enabled",
                            leaf=ConfigLeaf(
                                field="tool:execute",
                                static_options=[
                                    ConfigOption("default", "Default"),
                                    ConfigOption("on", "On"),
                                    ConfigOption("off", "Off"),
                                ],
                                kind="cycle",
                            ),
                        )
                    ],
                )
            ],
        ),
    ],
)
_VALUES = {
    "tips": "on",
    "theme": "dark",
    "timeout": "30",
    "api_key": "",
    "tool:execute": "default",
}


class Harness:
    def __init__(self, start_path: list[str] | None = None) -> None:
        self.applied: list[dict[str, str]] = []
        self.apply_error: str | None = None
        self.screen = ConfigScreen(_TREE, _VALUES, start_path or [], self._apply)
        self.app = Host(self.screen)

    async def _apply(self, changes: dict[str, str], _mcp: object) -> str | None:
        self.applied.append(changes)
        return self.apply_error

    def rows(self) -> list[str]:
        return [
            "  ".join(str(part.render()) for part in item.query(Static))
            for item in self.screen.query(ListItem)
        ]

    def options(self) -> list[str]:
        options = self.screen.query_one(OptionList)
        return [str(options.get_option_at_index(i).prompt) for i in range(options.option_count)]

    def breadcrumb(self) -> str:
        return str(self.screen.query_one("#config-breadcrumb", Static).render())

    @property
    def closed(self) -> bool:
        return self.app.screen is not self.screen


async def _press(pilot, *keys: str) -> None:
    for key in keys:
        await pilot.press(key)
        await pilot.pause()


class TestBrowsing:
    async def test_enter_opens_a_section_and_left_goes_back(self) -> None:
        h = Harness()
        async with h.app.run_test() as pilot:
            await pilot.pause()
            assert h.rows() == ["General", "Tools"]
            await _press(pilot, "enter")
            assert h.rows() == ["Look", "Tips  (On)", "Theme  (dark)", "Timeout  (30)", "API key"]
            await _press(pilot, "left")
            assert h.rows() == ["General", "Tools"]

    async def test_headers_are_skipped(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "up")
            await _press(pilot, "enter")
            assert h.rows()[1] == "Tips  (Off)"  # the highlight never landed on "Look"

    async def test_choices_open_a_list(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "enter")
            assert h.options() == ["● dark", "○ light"]
            await _press(pilot, "down", "enter")
            assert h.rows()[2] == "Theme  (light)"


class TestToggles:
    async def test_enter_flips_the_value_in_place(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter")
            assert h.rows()[1] == "Tips  (Off)"
            await _press(pilot, "enter")
            assert h.rows()[1] == "Tips  (On)"
            assert h.applied == []


class TestTypedValues:
    async def test_enter_edits_the_value_in_its_row(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "down", "enter")
            row = h.screen.query(ListItem)[3]
            editor = row.query_one(Input)
            assert editor.has_focus
            assert editor.value == "30"
            await _press(pilot, "backspace", "backspace", "4", "5", "enter")
            assert not h.screen.query(Input)
            assert h.rows()[3] == "Timeout  (45)"
            await _press(pilot, "down")  # the list has the keys again
            await _press(pilot, "enter")
            assert h.screen.query(ListItem)[4].query(Input)

    async def test_escape_keeps_the_original_value(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "down", "enter", "backspace", "9", "escape")
            assert not h.screen.query(Input)
            assert h.rows()[3] == "Timeout  (30)"
            assert h.rows()[0] == "Look"  # still on the same page

    async def test_an_invalid_value_is_refused_and_the_edit_stays_open(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "down", "enter", "backspace", "backspace", "x", "enter")
            assert h.screen.query_one(Input).value == "x"
            assert "Enter a whole number" in h.breadcrumb()
            await _press(pilot, "escape")
            assert h.rows()[3] == "Timeout  (30)"
            assert "Enter a whole number" not in h.breadcrumb()

    async def test_up_and_down_stay_in_the_edit(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "down", "enter", "up", "down", "down")
            assert h.screen.query(ListItem)[3].query_one(Input).has_focus

    async def test_clicking_another_row_cancels_the_edit(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "down", "enter", "9")
            await pilot.click(h.screen.query(ListItem)[1])
            await pilot.pause()
            assert not h.screen.query(Input)
            assert h.rows()[1] == "Tips  (Off)"
            assert h.rows()[3] == "Timeout  (30)"

    async def test_secrets_are_masked(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "down", "down", "down", "enter")
            assert h.screen.query_one(Input).password
            await _press(pilot, "s", "k", "enter")
            assert h.rows()[4] == "API key  (set)"


class TestToolPage:
    async def test_shows_the_description_and_cycles_the_enabled_row(self) -> None:
        h = Harness(["tools"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter")
            assert "Run Python code in the sandbox." in str(
                h.screen.query_one(".config-description", Static).render()
            )
            assert h.rows() == ["Enabled  (Default)"]
            await _press(pilot, "enter", "right")
            assert "On" in h.rows()[0]
            await _press(pilot, "right")
            assert "Off" in h.rows()[0]
            await _press(pilot, "right")
            assert "Default" in h.rows()[0]
            await _press(pilot, "left", "enter")
            assert h.rows() == ["Enabled  (Off)"]
            await _press(pilot, "left")  # the list has the keys again
            assert h.rows() == ["execute"]

    async def test_escape_keeps_the_original_value(self) -> None:
        h = Harness(["tools", "execute"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "right", "escape")
            assert h.rows() == ["Enabled  (Default)"]


class TestLeaving:
    async def test_without_changes_closes_straight_away(self) -> None:
        h = Harness()
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "escape")
            assert h.closed
            assert h.applied == []

    async def test_a_change_undone_is_no_change(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "enter", "escape", "escape")
            assert h.closed

    async def test_changes_are_applied_only_when_saved(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "escape", "escape")
            assert h.options() == ["Save changes", "Discard changes", "Keep editing"]
            assert h.applied == []
            await _press(pilot, "enter")
            assert h.applied == [{"tips": "off"}]
            assert h.closed

    async def test_discard_closes_without_applying(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "escape", "escape", "down", "enter")
            assert h.closed
            assert h.applied == []

    async def test_keep_editing_returns_with_the_changes(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "escape", "escape", "down", "down", "enter")
            assert not h.closed
            assert h.rows() == ["General", "Tools"]
            await _press(pilot, "enter")
            assert h.rows()[1] == "Tips  (Off)"

    async def test_escape_in_the_prompt_keeps_editing(self) -> None:
        h = Harness(["general"])
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "escape", "escape", "escape")
            assert not h.closed
            assert h.applied == []
            assert h.rows() == ["General", "Tools"]


class TestFailedSave:
    async def test_says_why_and_keeps_the_changes_unsaved(self) -> None:
        h = Harness(["general"])
        h.apply_error = "No API key configured for Anthropic."
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "escape", "escape", "enter")
            assert not h.closed
            assert "No API key configured for Anthropic." in h.breadcrumb()

            # Still to save: leaving asks again, and saving retries them.
            h.apply_error = None
            await _press(pilot, "escape")
            assert h.options() == ["Save changes", "Discard changes", "Keep editing"]
            await _press(pilot, "enter")
            assert h.applied == [{"tips": "off"}, {"tips": "off"}]
            assert h.closed


_MCP_TREE = ConfigNode(
    key="root",
    label="Configure",
    children=[
        ConfigNode(
            key="mcp", label="MCP Servers", leaf=ConfigLeaf(field="mcp_servers", kind="mcp_servers")
        )
    ],
)
_ALL_MODES = [
    "Available to: Agent",
    "[x] Execution mode",
    "[x] Plan mode",
    "[x] Self-review mode",
    "[x] Notebook mode",
    "[x] Computer use mode",
    "✕ Remove server",
]


class McpHarness(Harness):
    def __init__(self) -> None:
        self.applied = []
        self.applied_servers: list[object] = []
        server = MCPServerSpec(name="srv", url="http://srv")
        self.screen = ConfigScreen(_MCP_TREE, {}, ["mcp"], self._apply, [server])
        self.app = Host(self.screen)

    async def _apply(self, changes: dict[str, str], mcp: object) -> str | None:
        self.applied_servers.append(mcp)
        return None


class TestServerAgenticModes:
    async def test_a_server_opens_its_modes(self) -> None:
        h = McpHarness()
        async with h.app.run_test() as pilot:
            await pilot.pause()
            assert h.options()[0] == "srv — http://srv [dim](http)[/dim]"
            await _press(pilot, "enter")
            assert h.options() == _ALL_MODES

    async def test_a_mode_turned_off_is_saved(self) -> None:
        h = McpHarness()
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", *["down"] * 5, "enter")
            assert h.options()[5] == "[ ] Computer use mode"
            await _press(pilot, "escape")
            assert h.options()[0].endswith("· not in: Computer use mode[/dim]")
            await _press(pilot, "escape", "escape", "enter")  # leave, then Save changes
            [[saved]] = h.applied_servers
            assert saved == MCPServerSpec(
                name="srv", url="http://srv", modes=frozenset(AgentMode) - {AgentMode.COMPUTER_USE}
            )

    async def test_who_a_server_is_for_is_saved(self) -> None:
        h = McpHarness()
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", "enter")
            assert h.options()[0] == "Available to: Workers"
            await _press(pilot, "enter")
            assert h.options()[0] == "Available to: Agent and workers"
            await _press(pilot, "enter")
            assert h.options()[0] == "Available to: Agent"
            await _press(pilot, "enter", "escape")
            assert h.options()[0].endswith("· for: Workers[/dim]")
            await _press(pilot, "escape", "escape", "enter")  # leave, then Save changes
            [[saved]] = h.applied_servers
            assert saved == MCPServerSpec(name="srv", url="http://srv", available_to="workers")

    async def test_a_server_can_still_be_removed(self) -> None:
        h = McpHarness()
        async with h.app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter", *["down"] * 6, "enter")
            assert h.options() == ["+ Load from config file", "+ Add manually"]


class TestAddingALocalMcpServer:
    async def _fill_in(self, pilot: Pilot[None], *, command: str) -> None:
        await _press(pilot, "down", "down", "enter")  # + Add manually
        await _press(pilot, *"files", "down", "down", "enter", "enter")  # HTTP, SSE, command
        await _press(pilot, "up")
        await _press(pilot, *(("space" if c == " " else c) for c in command))
        await _press(pilot, "down", "down", *"KEY", "down", *"val")

    async def test_its_command_and_variables_are_saved(self) -> None:
        h = McpHarness()
        with patch("opendatasci._tui.screens.config_screen.check_mcp_server", AsyncMock()) as check:
            async with h.app.run_test() as pilot:
                await pilot.pause()
                await self._fill_in(pilot, command="npx pkg")
                await _press(pilot, *["down"] * 3, "enter")  # Add MCP server
                await _press(pilot, "enter")  # the result
                assert "files — npx pkg" in h.options()[1]
                await _press(pilot, "escape", "escape", "enter")  # leave, then Save changes
        expected = MCPServerSpec(
            name="files", transport="stdio", command="npx", args=["pkg"], env={"KEY": "val"}
        )
        check.assert_awaited_once_with(expected)
        assert h.applied_servers[0][-1] == expected

    @pytest.mark.parametrize(
        ("command", "erased", "message"),
        [
            ("npx 'pkg", 0, "The command can't be read: No closing quotation"),
            ("", 0, "Server name and command are required"),
            ("npx pkg", len("val"), "Each variable needs both a name and a value"),
        ],
    )
    async def test_a_mistake_in_the_form_is_said_and_nothing_is_run(
        self, command: str, erased: int, message: str
    ) -> None:
        h = McpHarness()
        with patch("opendatasci._tui.screens.config_screen.check_mcp_server", AsyncMock()) as check:
            async with h.app.run_test() as pilot:
                await pilot.pause()
                await self._fill_in(pilot, command=command)
                await _press(pilot, *["backspace"] * erased, *["down"] * 3, "enter")
                shown = str(h.screen.query_one("#config-breadcrumb", Static).render())
                assert message in shown
        check.assert_not_awaited()

    async def test_a_remote_server_with_a_header(self) -> None:
        h = McpHarness()
        with patch("opendatasci._tui.screens.config_screen.check_mcp_server", AsyncMock()) as check:
            async with h.app.run_test() as pilot:
                await pilot.pause()
                await _press(pilot, "down", "down", "enter", *"wiki", "down", *"http", "down")
                await _press(pilot, "down", *"Auth", "down", *"token", *["down"] * 3, "enter")
        check.assert_awaited_once_with(
            MCPServerSpec(name="wiki", url="http", headers={"Auth": "token"})
        )

    async def test_a_command_that_fails_says_why(self) -> None:
        h = McpHarness()
        with patch(
            "opendatasci._tui.screens.config_screen.check_mcp_server",
            AsyncMock(side_effect=ConnectionError("'npx' didn't start: [no such file]")),
        ):
            async with h.app.run_test() as pilot:
                await pilot.pause()
                await self._fill_in(pilot, command="npx pkg")
                await _press(pilot, *["down"] * 3, "enter")
                shown = str(h.app.screen.query_one(Static).render())
                assert "'npx' didn't start: [no such file]" in shown


async def test_a_skills_folder_must_exist(tmp_path: Path) -> None:
    tree = ConfigNode(
        key="root",
        label="Configure",
        children=[
            ConfigNode(key="skills_directory", label="Custom skills", leaf=build_skills_leaf())
        ],
    )
    screen = ConfigScreen(tree, {"skills_directory": "/nope"}, [], AsyncMock(return_value=None))
    async with Host(screen).run_test() as pilot:
        await pilot.pause()
        await _press(pilot, "enter", "enter")
        breadcrumb = str(screen.query_one("#config-breadcrumb", Static).render())
        assert "There is no folder at /nope" in breadcrumb
        screen.query_one(Input).value = str(tmp_path)
        await _press(pilot, "enter")
        assert not screen.query(Input)


class TestUnlistedChoices:
    async def test_a_choice_whose_list_cannot_be_had_says_why(self) -> None:
        def unlisted(staged: dict[str, str]) -> list[ConfigOption]:
            raise ModelListUnavailableError("Nothing answers at http://localhost:8000/v1")

        tree = ConfigNode(
            key="root",
            label="Configure",
            children=[
                ConfigNode(
                    key="model",
                    label="Model",
                    leaf=ConfigLeaf(field="model", options_provider=unlisted),
                )
            ],
        )
        screen = ConfigScreen(tree, {"model": "old"}, [], AsyncMock(return_value=None))
        app = Host(screen)
        async with app.run_test() as pilot:
            await pilot.pause()
            await _press(pilot, "enter")

            assert screen.query(Input)  # typed in its row
            breadcrumb = str(screen.query_one("#config-breadcrumb", Static).render())
            assert "Nothing answers at http://localhost:8000/v1" in breadcrumb
