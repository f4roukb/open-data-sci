"""The docs name every setting and extra there is, and their examples are valid Python."""

import ast
import importlib.util
import re
import textwrap
import tomllib
from pathlib import Path

import pytest

from opendatasci.configs import DesktopConfig, OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS
from opendatasci.tools import factory
from opendatasci.tools.base import OpenDataSciBaseTool

_ROOT = Path(__file__).parents[2]
_CONFIG_PAGE = (_ROOT / "docs" / "guides" / "settings.md").read_text()
_INSTALL_PAGES = ["README.md", "docs/get-started/installation.md"]
_EXTRAS = tomllib.loads((_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]


@pytest.mark.parametrize("section", [OpenDataSciConfig, DesktopConfig])
def test_the_config_page_has_every_setting_with_its_variable(
    section: type[OpenDataSciConfig] | type[DesktopConfig],
) -> None:
    for field in section.model_fields:
        if field != "desktop":
            assert f"| `{field}` | `{section.env_name(field)}` |" in _CONFIG_PAGE


def test_the_readme_has_every_variable() -> None:
    text = (_ROOT / "README.md").read_text()
    for section in (OpenDataSciConfig, DesktopConfig):
        for field in section.model_fields:
            if field != "desktop":
                assert f"`{section.env_name(field)}`" in text, field


@pytest.mark.parametrize("page", _INSTALL_PAGES)
def test_the_install_pages_have_every_extra(page: str) -> None:
    text = (_ROOT / page).read_text()
    for extra in _EXTRAS.keys() - {"docs"}:
        assert f"`{extra}`" in text, extra


def test_the_readme_has_the_extra_of_each_provider() -> None:
    text = (_ROOT / "README.md").read_text()
    for provider, spec in PROVIDER_SPECS.items():
        extra = f"`{spec.extra}`" if spec.extra is not None else "none"
        assert f"| `{provider.value}` | {extra} | `{spec.default_model}` |" in text


def test_the_models_page_has_the_default_models_of_each_provider() -> None:
    text = (_ROOT / "docs" / "guides" / "models.md").read_text()
    for provider, spec in PROVIDER_SPECS.items():
        row = rf"\| `{provider.value}` .*\| `{spec.default_model}` \| `{spec.default_secondary_model}` \|"
        assert re.search(row, text), provider


def test_the_tools_page_has_exactly_the_built_in_tools() -> None:
    assert factory  # importing it defines them all
    tools, pending = set(), list(OpenDataSciBaseTool.__subclasses__())
    while pending:
        tool = pending.pop()
        pending += tool.__subclasses__()
        if tool.__module__.startswith("opendatasci.") and hasattr(tool, "TOOL_NAME"):
            tools.add(tool.TOOL_NAME)
    text = (_ROOT / "docs" / "guides" / "tools.md").read_text()
    tables = text[text.index("## Built-in tools") : text.index("## Reference")]
    first_cells = re.findall(r"^\| (`[^|]*) \|", tables, re.M)
    assert set(re.findall(r"`(\w+)`", " ".join(first_cells))) == tools


def test_the_settings_page_has_a_yaml_file_that_loads(tmp_path: Path) -> None:
    [text] = re.findall(r"^```yaml\n(.*?)^```", _CONFIG_PAGE, re.M | re.S)
    (tmp_path / "opendatasci.yaml").write_text(text)
    config = OpenDataSciConfig.from_yaml(tmp_path / "opendatasci.yaml")
    assert config.desktop.code_exec_timeout == 3600
    assert [server.name for server in config.desktop.mcp_servers] == ["docs"]


def test_every_documented_install_command_names_extras_that_exist() -> None:
    files = [_ROOT / "README.md", *(_ROOT / "docs").rglob("*.md")]
    files += [
        f for f in (_ROOT / "examples").rglob("*") if f.suffix in {".md", ".py", ".yaml", ".ipynb"}
    ]
    for file in files:
        for extras in re.findall(r"open-data-sci\[([a-z0-9,]+)\]", file.read_text()):
            assert set(extras.split(",")) <= _EXTRAS.keys(), file


@pytest.mark.parametrize(
    "page", ["README.md", *(str(p.relative_to(_ROOT)) for p in (_ROOT / "docs").rglob("*.md"))]
)
def test_the_python_examples_are_valid(page: str) -> None:
    blocks = re.findall(r"^( *)```python\n(.*?)^\1```", (_ROOT / page).read_text(), re.M | re.S)
    for _, code in blocks:
        compile(textwrap.dedent(code), page, "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


def test_the_docs_site_shows_sphinx_references_as_code() -> None:
    pytest.importorskip("griffe")
    path = _ROOT / "dev" / "docs" / "sphinx_roles.py"
    spec = importlib.util.spec_from_file_location("sphinx_roles", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    docstring = "See :class:`~a.b.Name` and :meth:`run`::\n\n    run()"
    assert module.to_markdown(docstring) == "See `Name` and `run`:\n\n    run()"


def _anchors(page: Path) -> set[str]:
    """The anchor of each heading of *page*, as GitHub and MkDocs make them."""
    headings = re.findall(r"^#+ (.+)$", page.read_text(), re.M)
    words = (re.sub(r"[^\w\s-]", "", heading).strip().lower() for heading in headings)
    return {re.sub(r"\s", "-", each) for each in words}


@pytest.mark.parametrize(
    "file",
    [
        _ROOT / "README.md",
        _ROOT.parents[1] / "README.md",
        *(_ROOT / "examples").rglob("*.md"),
    ],
    ids=lambda path: str(path.relative_to(_ROOT.parents[1])),
)
def test_the_links_outside_the_site_lead_somewhere(file: Path) -> None:
    """MkDocs checks only the site's own links."""
    site = "https://opendatasci.readthedocs.io/en/stable/"
    for link in re.findall(r"\]\(([^)\s]+)\)", file.read_text()):
        target, _, anchor = link.partition("#")
        if target.startswith(site):
            page = _ROOT / "docs" / f"{target.removeprefix(site).strip('/') or 'index'}.md"
        elif target.startswith(("http:", "https:", "mailto:")):
            continue
        else:
            page = file.parent / target if target else file
        assert page.exists(), link
        assert not anchor or anchor in _anchors(page), link
