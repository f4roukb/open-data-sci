"""The example scripts and notebooks, run on a machine where the agent never ran."""

import ast
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from opendatasci.agents import agents_factory
from opendatasci.python_env import desktop as python_env_module
from tests.component.conftest import ReadyPythonEnv
from tests.component.model_server import ModelServer
from tests.component.test_sandbox_desktop_real import _srt_available

pytestmark = [
    pytest.mark.skipif(not _srt_available(), reason="needs the real sandbox"),
    # As in test_sandbox_desktop_real: the sandbox's proxies live on one event loop.
    pytest.mark.asyncio(loop_scope="module"),
]

_EXAMPLES = Path(__file__).parents[2] / "examples"


class _PythonEnvToBuild(ReadyPythonEnv):
    """Not there until it is built."""

    _built = False

    async def is_ready(self) -> bool:
        return self._built

    async def ensure(self, on_output: Any = None) -> None:
        self._built = True


@pytest.fixture(autouse=True)
def new_machine(
    python_env: ReadyPythonEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _PythonEnvToBuild()
    for module in (agents_factory, python_env_module):
        monkeypatch.setattr(module, "create_desktop_python_env", lambda **_: env)
    monkeypatch.chdir(tmp_path)


async def _run(source: str, names: dict[str, Any]) -> None:
    code = compile(source, "example", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    result = eval(code, names)
    if inspect.isawaitable(result):
        await result


@pytest.mark.parametrize("path", sorted(_EXAMPLES.glob("scripts/*.py")), ids=lambda p: p.stem)
async def test_a_script_writes_its_reports(path: Path, model: ModelServer) -> None:
    names: dict[str, Any] = {"__name__": "example"}
    await _run(path.read_text(), names)
    names["OpenDataSciConfig"] = lambda **_: model.config()
    model.will_reply("Up 1%.", "Up 2%.", "Up 3%.")
    await names["main"]()
    reports = [report.read_text() for report in sorted(Path("reports").iterdir())]
    assert [report.split()[-1] for report in reports] == ["1%.", "2%.", "3%."]


@pytest.mark.parametrize("path", sorted(_EXAMPLES.glob("notebooks/*.ipynb")), ids=lambda p: p.stem)
async def test_a_notebook_runs_from_top_to_bottom(
    path: Path, model: ModelServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("opendatasci.OpenDataSciConfig", lambda **_: model.config())
    model.will_reply("A profile.", "A classifier.", "The drivers.")
    names: dict[str, Any] = {"__name__": "example"}
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            await _run("".join(cell["source"]), names)
    assert [names[each] for each in ("eda", "model_report", "interpretation")] == [
        "A profile.",
        "A classifier.",
        "The drivers.",
    ]
