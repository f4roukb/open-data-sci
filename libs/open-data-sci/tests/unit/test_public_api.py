"""The public API: the names in the ``__all__`` of the modules below.

``docs/api/index.md`` promises they keep their place, so moving or removing one
is a breaking change. Everything else may change at any time.
"""

import importlib
import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]

PUBLIC_MODULES = [
    "opendatasci",
    "opendatasci.agents",
    "opendatasci.agents.desktop_sessions",
    "opendatasci.api.a2a",
    "opendatasci.aws_credentials",
    "opendatasci.communication",
    "opendatasci.communication.desktop",
    "opendatasci.computer_use",
    "opendatasci.configs",
    "opendatasci.context",
    "opendatasci.context.aws",
    "opendatasci.context.desktop",
    "opendatasci.human_inputs",
    "opendatasci.inboxes",
    "opendatasci.inboxes.desktop",
    "opendatasci.integrations",
    "opendatasci.integrations.aws",
    "opendatasci.memory.chat_memory",
    "opendatasci.memory.messages",
    "opendatasci.models",
    "opendatasci.notebooks",
    "opendatasci.notebooks.desktop",
    "opendatasci.python_env",
    "opendatasci.python_env.desktop",
    "opendatasci.remote_notebooks",
    "opendatasci.remote_notebooks.aws",
    "opendatasci.sandbox",
    "opendatasci.sandbox.aws",
    "opendatasci.sandbox.desktop",
    "opendatasci.skills",
    "opendatasci.skills.aws",
    "opendatasci.skills.desktop",
    "opendatasci.streaming",
    "opendatasci.tasks",
    "opendatasci.tasks.aws",
    "opendatasci.tasks.desktop",
    "opendatasci.tasks.manager",
    "opendatasci.tools",
    "opendatasci.workspace",
    "opendatasci.workspace.aws",
    "opendatasci.workspace.desktop",
]

_IMPORT = re.compile(r"^[ \t]*from (opendatasci[\w.]*) import (\([^)]*\)|[^\n]+)", re.MULTILINE)


def _documents() -> Iterator[tuple[str, str]]:
    """Every documentation page and example, as (path, text)."""
    files = [ROOT / "README.md"]
    for folder in ("docs", "examples"):
        files += [p for p in (ROOT / folder).rglob("*") if p.suffix in {".md", ".py", ".ipynb"}]
    for path in files:
        text = path.read_text()
        if path.suffix == ".ipynb":
            text = "\n".join("".join(cell["source"]) for cell in json.loads(text)["cells"])
        yield str(path.relative_to(ROOT)), text


def _documented_imports() -> set[tuple[str, str, str]]:
    found = set()
    for path, text in _documents():
        for module, names in _IMPORT.findall(text):
            for name in re.sub(r"#.*", "", names).strip("()").replace("\n", ",").split(","):
                if name.strip():
                    found.add((path, module, name.split(" as ")[0].strip()))
    return found


@pytest.mark.parametrize("module", PUBLIC_MODULES)
def test_every_declared_name_exists(module: str) -> None:
    imported = importlib.import_module(module)
    assert imported.__all__
    for name in imported.__all__:
        assert hasattr(imported, name), name


def test_docs_and_examples_import_only_the_public_api() -> None:
    documented = _documented_imports()
    assert len(documented) > 50  # the pattern still finds them
    private = {
        (path, module, name)
        for path, module, name in documented
        if module not in PUBLIC_MODULES or name not in importlib.import_module(module).__all__
    }
    assert not private


def test_everything_in_the_reference_is_public() -> None:
    public = [
        getattr(module, name)
        for module in map(importlib.import_module, PUBLIC_MODULES)
        for name in module.__all__
    ]
    for path, text in _documents():
        for reference in re.findall(r"^::: (\S+)", text, re.MULTILINE):
            module, _, name = reference.rpartition(".")
            documented = getattr(importlib.import_module(module), name)
            if not hasattr(documented, "__path__") and not hasattr(documented, "__file__"):
                assert any(documented is each for each in public), f"{path}: {reference}"


def test_the_reference_lists_the_public_modules() -> None:
    index = (ROOT / "docs" / "api" / "index.md").read_text()
    assert [m for m in PUBLIC_MODULES if f"| `{m}` |" not in index] == []
