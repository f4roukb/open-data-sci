"""Component tests for StartupWizardScreen, driven through Textual's pilot.

The wizard only collects choices: nothing is installed or saved until the user
picks "Begin setup" on its last page, and Ctrl+D quits without confirming.
"""

from typing import Callable
from unittest.mock import patch

import pytest
from textual.app import App
from textual.screen import Screen
from textual.widgets import Input, OptionList, Static

from opendatasci._tui.config.config_tree import ConfigLeaf, ConfigOption
from opendatasci._tui.screens.startup_wizard_screen import StartupWizardScreen
from opendatasci._tui.style import theme
from opendatasci.entities.providers import ModelListUnavailableError


class Host(App[None]):
    """Hosts one screen, with the $ods-* CSS variables the real app exposes."""

    def __init__(self, screen: Screen) -> None:
        super().__init__()
        self._first_screen = screen
        self.exits = 0

    def get_css_variables(self) -> dict[str, str]:
        variables = super().get_css_variables()
        variables.update({f"ods-{key.replace('_', '-')}": v for key, v in theme.active.items()})
        return variables

    def on_mount(self) -> None:
        self.push_screen(self._first_screen)

    def exit(self, *args, **kwargs) -> None:  # type: ignore[override]
        self.exits += 1


def option_ids(screen: Screen) -> list[str | None]:
    options = screen.query_one(OptionList)
    return [options.get_option_at_index(i).id for i in range(options.option_count)]


def static_text(screen: Screen, selector: str) -> str:
    return str(screen.query_one(selector, Static).render())


_PROVIDER = ConfigLeaf(
    field="provider", static_options=[ConfigOption("a", "A"), ConfigOption("b", "B")]
)
_MODEL = ConfigLeaf(
    field="model", static_options=[ConfigOption("m1", "M1"), ConfigOption("m2", "M2")]
)
_KEY = ConfigLeaf(field="b_key", secret=True)


def _steps(staged: dict[str, str]) -> list[tuple[str, list[ConfigLeaf]]]:
    steps = [("Provider", [_PROVIDER]), ("Model", [_MODEL])]
    if staged.get("provider") == "b":
        steps.append(("B key", [_KEY]))  # asked only for the provider that needs it
    return steps


class Harness:
    def __init__(
        self,
        staged: dict[str, str] | None = None,
        *,
        steps: Callable[[dict[str, str]], list[tuple[str, list[ConfigLeaf]]]] = _steps,
        at_summary: bool = False,
        welcome: str | None = None,
    ) -> None:
        self.confirmed: list[dict[str, str]] = []
        self.screen = StartupWizardScreen(
            steps,
            {"provider": "a", "model": "m1", **(staged or {})},
            summary="Almost done",
            welcome=welcome,
            on_confirm=self.confirmed.append,
            at_summary=at_summary,
        )
        self.app = Host(self.screen)

    def prompt(self) -> str:
        return static_text(self.screen, "#wizard-prompt")


async def test_confirms_the_choices_only_on_begin_setup() -> None:
    harness = Harness()
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")  # provider b
        await pilot.press("enter")  # model m1
        await pilot.press(*"secret", "enter")  # b's key

        assert "Almost done" in static_text(harness.screen, "#wizard-prompt")
        assert option_ids(harness.screen) == ["begin"]
        assert harness.confirmed == []

        await pilot.press("enter")

        assert harness.confirmed == [{"provider": "b", "model": "m1", "b_key": "secret"}]


async def test_a_secret_is_typed_masked() -> None:
    harness = Harness({"provider": "b"})
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter", "enter")

        assert harness.screen.query_one(Input).password is True


async def test_an_empty_answer_is_not_accepted() -> None:
    harness = Harness({"provider": "b"})
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter", "enter", "enter")

        assert "B key" in harness.prompt()


@pytest.mark.parametrize("key", ["shift+tab", "escape"])
async def test_going_back_keeps_the_choice(key: str) -> None:
    harness = Harness()
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")
        assert "Model" in harness.prompt()

        await pilot.press(key)

        assert "Provider" in harness.prompt()
        assert harness.screen.query_one(OptionList).highlighted == 1  # "b" is still chosen


@pytest.mark.parametrize("key", ["shift+tab", "escape"])
async def test_going_back_on_the_first_step_stays_there(key: str) -> None:
    harness = Harness()
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press(key)

        assert "Provider" in harness.prompt()
        assert harness.app.exits == 0


@pytest.mark.parametrize("key", ["shift+tab", "escape"])
async def test_back_from_the_last_page_returns_to_the_last_step(key: str) -> None:
    harness = Harness(at_summary=True)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press(key)

        assert "Model" in harness.prompt()
        assert harness.confirmed == []


@pytest.mark.parametrize("key", ["ctrl+d", "super+d"])
async def test_ctrl_or_cmd_d_quits_without_confirming_anything(key: str) -> None:
    for at_summary in (False, True):
        harness = Harness(at_summary=at_summary)
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press(key)

            assert harness.app.exits == 1
            assert harness.confirmed == []


async def test_ctrl_d_quits_from_a_text_input_too() -> None:
    harness = Harness(steps=lambda staged: [("B key", [_KEY])])
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        assert harness.screen.query_one(Input).has_focus

        await pilot.press("ctrl+d")

        assert harness.app.exits == 1


async def test_with_nothing_to_ask_it_opens_on_the_last_page() -> None:
    harness = Harness(steps=lambda staged: [])
    async with harness.app.run_test() as pilot:
        await pilot.pause()

        assert option_ids(harness.screen) == ["begin"]


async def test_picking_a_theme_previews_it_without_saving() -> None:
    theme_leaf = ConfigLeaf(
        field="theme", static_options=[ConfigOption("dark", "dark"), ConfigOption("light", "light")]
    )
    harness = Harness({"theme": "dark"}, steps=lambda staged: [("Theme", [theme_leaf])])
    with (
        patch("opendatasci._tui.style.theme.set_active", return_value=True) as preview,
        patch("opendatasci._tui.config.settings.save_settings_values") as save,
    ):
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("down", "enter")

            preview.assert_called_with("light")
            save.assert_not_called()


_URL = ConfigLeaf(
    field="url",
    text_default="http://localhost:8000/v1",
    validate=lambda value: None if value.startswith("http") else "Enter a URL",
)


def _url_steps(staged: dict[str, str]) -> list[tuple[str, list[ConfigLeaf]]]:
    return [("Server URL", [_URL])]


async def test_a_text_step_starts_with_its_default() -> None:
    harness = Harness(steps=_url_steps)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        assert harness.screen.query_one(Input).value == "http://localhost:8000/v1"

        await pilot.press("enter", "enter")

        assert harness.confirmed[0]["url"] == "http://localhost:8000/v1"


async def test_a_value_already_chosen_wins_over_the_default() -> None:
    harness = Harness({"url": "http://gpu-box:8080/v1"}, steps=_url_steps)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        assert harness.screen.query_one(Input).value == "http://gpu-box:8080/v1"


async def test_an_invalid_value_is_refused_with_the_reason() -> None:
    harness = Harness(steps=_url_steps)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        harness.screen.query_one(Input).value = "gpu-box:8080"
        await pilot.press("enter")

        assert "Server URL" in harness.prompt()
        assert "Enter a URL" in static_text(harness.screen, "#wizard-error")

        harness.screen.query_one(Input).value = "http://gpu-box:8080/v1"
        await pilot.press("enter", "enter")

        assert harness.confirmed[0]["url"] == "http://gpu-box:8080/v1"


async def test_an_optional_value_may_be_left_empty() -> None:
    optional = ConfigLeaf(field="token", secret=True, allow_empty=True)
    harness = Harness(steps=lambda staged: [("Token", [optional])])
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter", "enter")

        assert harness.confirmed[0]["token"] == ""


async def test_two_text_steps_in_a_row() -> None:
    optional = ConfigLeaf(field="token", secret=True, allow_empty=True)
    harness = Harness(steps=lambda staged: [("Server URL", [_URL]), ("Token", [optional])])
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        harness.screen.query_one(Input).value = "nope"
        await pilot.press("enter")  # refused: the error shows
        harness.screen.query_one(Input).value = "http://box/v1"
        await pilot.press("enter")
        await pilot.pause()

        assert "Token" in harness.prompt()
        assert static_text(harness.screen, "#wizard-error") == ""  # cleared for the new step

        await pilot.press("enter", "enter")

        assert harness.confirmed[0] == {
            "provider": "a",
            "model": "m1",
            "url": "http://box/v1",
            "token": "",
        }


def _unlisted(staged: dict[str, str]) -> list[ConfigOption]:
    raise ModelListUnavailableError("Nothing answers at http://localhost:8000/v1")


async def test_a_list_that_cannot_be_had_says_why_and_takes_a_typed_value() -> None:
    model = ConfigLeaf(field="model", options_provider=_unlisted)
    harness = Harness(steps=lambda staged: [("Server URL", [_URL]), ("Model", [model])])
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        assert static_text(harness.screen, "#wizard-notice") == ""

        await pilot.press("enter")  # the URL as it is
        await pilot.pause()

        notice = static_text(harness.screen, "#wizard-notice")
        assert "Nothing answers at http://localhost:8000/v1" in notice
        assert "Shift+Tab" in notice
        harness.screen.query(Input).last().value = "my-model"
        await pilot.press("enter")
        await pilot.pause()

        assert static_text(harness.screen, "#wizard-notice") == ""  # gone on the next page
        await pilot.press("enter")
        assert harness.confirmed[0]["model"] == "my-model"


class TestSeveralInputsOnOnePage:
    @staticmethod
    def _harness() -> Harness:
        token = ConfigLeaf(field="token", text_placeholder="Key", secret=True, allow_empty=True)
        return Harness(steps=lambda staged: [("Provider", [_PROVIDER]), ("Server", [_URL, token])])

    async def test_enter_goes_through_them_then_on(self) -> None:
        harness = self._harness()
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            url, token = harness.screen.query(Input)
            assert url.has_focus and token.password

            await pilot.press("enter")
            assert token.has_focus and harness.prompt() == "Server"

            await pilot.press(*"key", "enter", "enter")

            assert harness.confirmed[0]["url"] == "http://localhost:8000/v1"
            assert harness.confirmed[0]["token"] == "key"

    async def test_a_field_left_with_tab_is_still_checked(self) -> None:
        harness = self._harness()
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            url, token = harness.screen.query(Input)
            url.value = "nope"
            await pilot.press("tab")
            assert token.has_focus

            await pilot.press("enter")

            assert harness.prompt() == "Server"
            assert "Enter a URL" in static_text(harness.screen, "#wizard-error")
            assert url.has_focus

    @pytest.mark.parametrize("key", ["shift+tab", "escape"])
    async def test_goes_back_a_field_then_a_step(self, key: str) -> None:
        harness = self._harness()
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press("tab", key)
            assert harness.screen.query(Input).first().has_focus
            assert harness.prompt() == "Server"

            await pilot.press(key)
            assert harness.prompt() == "Provider"


class TestWelcome:
    async def test_comes_first_and_leads_to_the_steps_and_back(self) -> None:
        harness = Harness(welcome="Hello!")
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            assert harness.prompt() == "Hello!"
            assert option_ids(harness.screen) == ["start", "later"]

            await pilot.press("enter")
            assert harness.prompt() == "Provider"

            await pilot.press("shift+tab")
            assert harness.prompt() == "Hello!"

            await pilot.press("shift+tab")  # nothing before it
            assert harness.prompt() == "Hello!"

    async def test_later_quits_without_confirming_anything(self) -> None:
        harness = Harness(welcome="Hello!")
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("down", "enter")

            assert harness.app.exits == 1
            assert harness.confirmed == []

    async def test_is_not_shown_when_coming_back_to_the_last_page(self) -> None:
        harness = Harness(welcome="Hello!", at_summary=True)
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            assert harness.prompt() == "Almost done"


async def test_a_choice_that_cannot_work_is_refused_with_the_reason() -> None:
    leaf = ConfigLeaf(
        field="provider",
        static_options=[ConfigOption("a", "A"), ConfigOption("b", "B")],
        validate=lambda value: "A needs 'x'. Run: pip install x" if value == "a" else None,
    )
    harness = Harness(steps=lambda staged: [("Provider", [leaf]), ("Model", [_MODEL])])
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter")
        assert "Provider" in harness.prompt()
        assert "pip install x" in static_text(harness.screen, "#wizard-error")
        await pilot.press("down", "enter")
        assert "Model" in harness.prompt()
