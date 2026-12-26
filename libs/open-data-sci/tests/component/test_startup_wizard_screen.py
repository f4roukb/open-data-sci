"""Component tests for StartupWizardScreen, driven through Textual's pilot.

The wizard only collects choices: nothing is installed or saved until the user
picks "Begin setup" on its last page, and Escape quits without confirming.
"""

from typing import Callable
from unittest.mock import patch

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


def _steps(staged: dict[str, str]) -> list[tuple[str, ConfigLeaf]]:
    steps = [("Provider", _PROVIDER), ("Model", _MODEL)]
    if staged.get("provider") == "b":
        steps.append(("B key", _KEY))  # asked only for the provider that needs it
    return steps


class Harness:
    def __init__(
        self,
        staged: dict[str, str] | None = None,
        *,
        steps: Callable[[dict[str, str]], list[tuple[str, ConfigLeaf]]] = _steps,
        at_summary: bool = False,
    ) -> None:
        self.confirmed: list[dict[str, str]] = []
        self.screen = StartupWizardScreen(
            steps,
            {"provider": "a", "model": "m1", **(staged or {})},
            summary=lambda staged: [f"Use provider {staged['provider']}"],
            on_confirm=self.confirmed.append,
            at_summary=at_summary,
        )
        self.app = Host(self.screen)

    def title(self) -> str:
        return static_text(self.screen, "#wizard-title")


async def test_confirms_the_choices_only_on_begin_setup() -> None:
    harness = Harness()
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")  # provider b
        await pilot.press("enter")  # model m1
        await pilot.press(*"secret", "enter")  # b's key

        assert "Use provider b" in static_text(harness.screen, "#wizard-body Static")
        assert option_ids(harness.screen) == ["begin", "back"]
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

        assert "B key" in harness.title()


async def test_shift_tab_goes_back_and_keeps_the_choice() -> None:
    harness = Harness()
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")
        assert "Model" in harness.title()

        await pilot.press("shift+tab")

        assert "Provider" in harness.title()
        assert harness.screen.query_one(OptionList).highlighted == 1  # "b" is still chosen


async def test_shift_tab_on_the_first_step_stays_there() -> None:
    harness = Harness()
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("shift+tab")

        assert "Provider" in harness.title()
        assert harness.app.exits == 0


async def test_back_from_the_last_page_returns_to_the_last_step() -> None:
    harness = Harness(at_summary=True)
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("down", "enter")  # "Back"

        assert "Model" in harness.title()
        assert harness.confirmed == []


async def test_escape_quits_without_confirming_anything() -> None:
    for at_summary in (False, True):
        harness = Harness(at_summary=at_summary)
        async with harness.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("escape")

            assert harness.app.exits == 1
            assert harness.confirmed == []


async def test_with_nothing_to_ask_it_opens_on_the_last_page() -> None:
    harness = Harness(steps=lambda staged: [])
    async with harness.app.run_test() as pilot:
        await pilot.pause()

        assert option_ids(harness.screen) == ["begin"]  # no step to go back to


async def test_picking_a_theme_previews_it_without_saving() -> None:
    theme_leaf = ConfigLeaf(
        field="theme", static_options=[ConfigOption("dark", "dark"), ConfigOption("light", "light")]
    )
    harness = Harness({"theme": "dark"}, steps=lambda staged: [("Theme", theme_leaf)])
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


def _url_steps(staged: dict[str, str]) -> list[tuple[str, ConfigLeaf]]:
    return [("Server URL", _URL)]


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

        assert "Server URL" in harness.title()
        assert "Enter a URL" in static_text(harness.screen, "#wizard-error")

        harness.screen.query_one(Input).value = "http://gpu-box:8080/v1"
        await pilot.press("enter", "enter")

        assert harness.confirmed[0]["url"] == "http://gpu-box:8080/v1"


async def test_an_optional_value_may_be_left_empty() -> None:
    optional = ConfigLeaf(field="token", secret=True, allow_empty=True)
    harness = Harness(steps=lambda staged: [("Token", optional)])
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("enter", "enter")

        assert harness.confirmed[0]["token"] == ""


async def test_two_text_steps_in_a_row() -> None:
    optional = ConfigLeaf(field="token", secret=True, allow_empty=True)
    harness = Harness(steps=lambda staged: [("Server URL", _URL), ("Token", optional)])
    async with harness.app.run_test() as pilot:
        await pilot.pause()
        harness.screen.query_one(Input).value = "nope"
        await pilot.press("enter")  # refused: the error shows
        harness.screen.query_one(Input).value = "http://box/v1"
        await pilot.press("enter")
        await pilot.pause()

        assert "Token" in harness.title()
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
    harness = Harness(steps=lambda staged: [("Server URL", _URL), ("Model", model)])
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
