"""The docs name every setting and extra there is."""

import re
import tomllib
from pathlib import Path

import pytest

from opendatasci.configs import DesktopConfig, OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS

_ROOT = Path(__file__).parents[2]
_CONFIG_PAGE = (_ROOT / "docs" / "api" / "config.md").read_text()
_INSTALL_PAGES = ["README.md", "docs/getting-started.md"]
_EXTRAS = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]


@pytest.mark.parametrize("section", [OpenDataSciConfig, DesktopConfig])
def test_the_config_page_has_every_setting_with_its_variable(
    section: type[OpenDataSciConfig] | type[DesktopConfig],
) -> None:
    for field in section.model_fields:
        if field != "desktop":
            assert f"| `{field}` | `{section.env_name(field)}` |" in _CONFIG_PAGE


@pytest.mark.parametrize("page", _INSTALL_PAGES)
def test_the_install_pages_have_every_variable_and_extra(page: str) -> None:
    text = (_ROOT / page).read_text()
    for section in (OpenDataSciConfig, DesktopConfig):
        for field in section.model_fields:
            if field != "desktop":
                assert f"`{section.env_name(field)}`" in text, field
    for extra in _EXTRAS.keys() - {"docs"}:
        assert f"`{extra}`" in text, extra


def test_the_readme_has_the_extra_of_each_provider() -> None:
    text = (_ROOT / "README.md").read_text()
    for provider, spec in PROVIDER_SPECS.items():
        extra = f"`{spec.extra}`" if spec.extra is not None else "none"
        assert f"| `{provider.value}` | {extra} | `{spec.default_model}` |" in text


def test_every_documented_install_command_names_extras_that_exist() -> None:
    files = [_ROOT / "README.md", *(_ROOT / "docs").rglob("*.md")]
    files += [
        f for f in (_ROOT / "examples").rglob("*") if f.suffix in {".md", ".py", ".yaml", ".ipynb"}
    ]
    for file in files:
        for extras in re.findall(r"open-data-sci\[([a-z,]+)\]", file.read_text()):
            assert set(extras.split(",")) <= _EXTRAS.keys(), file
