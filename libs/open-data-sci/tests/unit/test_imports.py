"""What importing the library loads."""

import subprocess
import sys

import pytest

DESKTOP_MODULES = [
    "opendatasci.agents.agents_factory",
    "opendatasci.communication.desktop",
    "opendatasci.context.desktop",
    "opendatasci.integrations.desktop",
    "opendatasci.python_env.desktop",
    "opendatasci.sandbox.srt",
    "opendatasci.session.desktop_session_manager",
    "opendatasci.skills.desktop_store",
    "opendatasci.tasks.desktop_task_manager",
    "opendatasci.workspace.desktop",
]


def _loaded_desktop_modules(code: str) -> list[str]:
    script = (
        f"{code}\nimport sys\nprint(sorted(m for m in {DESKTOP_MODULES!r} if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout
    return eval(out)  # noqa: S307 — our own script's output


@pytest.mark.parametrize(
    "code",
    [
        "import opendatasci",
        "from opendatasci import Agent, Invocation, OpenDataSciConfig",
        "import opendatasci.agents.agents",
        "import opendatasci.context, opendatasci.session, opendatasci.skills",
        "import opendatasci.tasks, opendatasci.sandbox, opendatasci.workspace",
        "import opendatasci.integrations",
    ],
)
def test_the_agent_and_interfaces_load_no_desktop_code(code: str) -> None:
    # A cloud service wires its own implementations, so it never loads these.
    assert _loaded_desktop_modules(code) == []


def test_desktop_names_load_on_first_use() -> None:
    loaded = _loaded_desktop_modules(
        "from opendatasci import create_desktop_agent, DesktopWorkspace"
    )
    assert {"opendatasci.agents.agents_factory", "opendatasci.workspace.desktop"} <= set(loaded)
