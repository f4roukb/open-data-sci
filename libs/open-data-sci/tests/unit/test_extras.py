"""The optional packages: what works without them, and what the errors say."""

import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest

from opendatasci._tui import cli
from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS, Provider
from opendatasci.models import factory

_PYPROJECT = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
_EXTRAS = _PYPROJECT["project"]["optional-dependencies"]

# The import names of the packages that only an extra installs.
_OPTIONAL = [
    "a2a",
    "azure",
    "boto3",
    "botocore",
    "jeepney",
    "langchain_anthropic",
    "langchain_aws",
    "langchain_google_genai",
    "langchain_google_vertexai",
    "langchain_ollama",
    "langchain_openai",
    "langgraph.checkpoint.sqlite",
    "rich",
    "sandbox_runtime",
    "textual",
    "uv",
]

_AWS = {"boto3", "botocore", "langchain_aws"}


def _run_without(missing: list[str], code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in an interpreter where the packages *missing* can't be imported."""
    block = f"import sys; sys.modules.update(dict.fromkeys({missing!r}))\n"
    return subprocess.run([sys.executable, "-c", block + code], capture_output=True, text=True)


def test_the_sdk_imports_without_any_extra() -> None:
    result = _run_without(
        _OPTIONAL,
        "from opendatasci import Agent, OpenDataSciConfig, DesktopWorkspace\n"
        "import opendatasci.agents, opendatasci.communication, opendatasci.computer_use\n"
        "import opendatasci.context, opendatasci.human_inputs, opendatasci.integrations\n"
        "import opendatasci.models, opendatasci.notebooks, opendatasci.python_env\n"
        "import opendatasci.sandbox, opendatasci.skills, opendatasci.streaming\n"
        "import opendatasci.tasks, opendatasci.tools, opendatasci.workspace\n"
        "import opendatasci.tools.factory\n",
    )
    assert result.returncode == 0, result.stderr


def test_an_aws_service_needs_only_the_aws_extra() -> None:
    pytest.importorskip("langchain_aws")
    result = _run_without(
        [name for name in _OPTIONAL if name not in _AWS],
        "import opendatasci.aws_credentials\n"
        "from opendatasci import OpenDataSciConfig\n"
        "from opendatasci.models.factory import create_model\n"
        "for module in ('context', 'integrations', 'sandbox', 'skills', 'tasks', 'workspace'):\n"
        "    __import__(f'opendatasci.{module}.aws')\n"
        "create_model(OpenDataSciConfig(provider='bedrock'))\n",
    )
    assert result.returncode == 0, result.stderr


def test_a_desktop_agent_says_which_extra_it_needs() -> None:
    result = _run_without(["sandbox_runtime"], "from opendatasci import create_desktop_agent")
    assert "ImportError: create_desktop_agent needs 'sandbox_runtime'" in result.stderr
    assert "pip install 'open-data-sci[desktop]'" in result.stderr


def test_the_command_says_which_extra_it_needs() -> None:
    result = _run_without(["textual"], "from opendatasci._tui.cli import main; main()")
    assert result.returncode == 1
    assert "pip install 'open-data-sci[tui]'" in result.stderr
    assert "Traceback" not in result.stderr


def test_the_command_runs_the_app() -> None:
    with patch("opendatasci._tui.app.main") as run:
        cli.main()
    run.assert_called_once_with()


@pytest.mark.parametrize("provider", Provider)
def test_a_provider_says_which_extra_it_needs(provider: Provider) -> None:
    spec = PROVIDER_SPECS[provider]
    assert spec.extra in _EXTRAS
    config = OpenDataSciConfig(
        provider=provider, azure_api_key="k", azure_endpoint="https://a.openai.azure.com"
    )
    missing = ModuleNotFoundError("No module named 'client'", name="client")
    for create in (factory.create_model, factory.create_secondary_model):
        with patch.object(factory, "import_function", side_effect=missing):
            with pytest.raises(ImportError) as error:
                create(config)
        assert str(error.value) == (
            f"{spec.label} needs 'client'. Run: pip install 'open-data-sci[{spec.extra}]'"
        )


def test_the_terminal_app_brings_the_desktop_and_the_small_providers() -> None:
    [included] = [d for d in _EXTRAS["tui"] if d.startswith("open-data-sci[")]
    names = set(included.removeprefix("open-data-sci[").removesuffix("]").split(","))
    assert names == {"desktop"} | {spec.extra for spec in PROVIDER_SPECS.values()} - {"aws", "gcp"}
