"""The desktop agent from end to end: what ``create_desktop_agent`` gives, with its real
tools, sandbox and saved conversations, talking over HTTP to a scripted model server.

These tests look only at what the user gets (events, files) and what the model is sent.
"""

import os
import sys
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from opendatasci import Invocation, OpenDataSciConfig, create_desktop_agent
from opendatasci._utils.fs_utils import session_temp_dir
from opendatasci.agents import agents_factory
from opendatasci.agents.agents import Agent
from opendatasci.python_env import vulnerabilities
from opendatasci.python_env.desktop import CommandResult, DesktopPythonEnv, LineCallback
from opendatasci.sandbox import desktop as desktop_module
from opendatasci.streaming import (
    ApprovalRequiredEvent,
    ErrorEvent,
    ResponseEvent,
    ToolResultEvent,
)
from tests.component.model_server import (
    MODEL,
    SECONDARY_MODEL,
    ModelServer,
    Request,
    calls,
    has_image,
    run_model_server,
    system_prompt,
    tool_results,
    tools_offered,
)
from tests.component.test_sandbox_desktop_real import _srt_available

pytestmark = [
    pytest.mark.skipif(not _srt_available(), reason="needs the real sandbox"),
    # As in test_sandbox_desktop_real: the sandbox's proxies live on one event loop.
    pytest.mark.asyncio(loop_scope="module"),
]


class _TestsPythonEnv(DesktopPythonEnv):
    """The Python environment the tests run in, ready to use, which nothing is
    really installed into: *installs* has what the installer was asked for."""

    def __init__(self) -> None:
        super().__init__(
            Path(sys.prefix),
            uv_bin=Path("uv"),
            requirements_file=Path("unused"),
            operating_system=OpenDataSciConfig().operating_system,
            run=self._uv,
        )
        self.latest = "1.0"
        self.installs: list[list[str]] = []

    async def is_ready(self) -> bool:
        return True

    async def _uv(
        self, argv: Sequence[str], env: Mapping[str, str], on_line: LineCallback | None
    ) -> CommandResult:
        if "--dry-run" not in argv:
            self.installs.append(list(argv))
        return CommandResult(0, f"Resolved 1 package in 2ms\n + somelib=={self.latest}\n")


@pytest.fixture(autouse=True)
def python_env(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> _TestsPythonEnv:
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.setattr(desktop_module, "_allowed_domains", [])
    env = _TestsPythonEnv()
    monkeypatch.setattr(agents_factory, "create_desktop_python_env", lambda **_: env)
    return env


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModelServer]:
    with run_model_server() as server:
        monkeypatch.setattr(vulnerabilities, "_OSV_QUERY_URL", f"{server.url}/osv")
        yield server


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "sales.csv").write_text("month;revenue\njan;1,5\nfeb;2,5\n")
    Image.new("RGB", (40, 30), "white").save(folder / "chart.png")
    return folder


def _agent(workspace: Path, model: ModelServer, session_id: str = "s", **config: Any) -> Agent:
    settings = OpenDataSciConfig(
        provider="openai_compatible_server",
        model=MODEL,
        secondary_model=SECONDARY_MODEL,
        llm_server_base_url=f"{model.url}/v1",
        **config,
    )
    return create_desktop_agent(workspace, session_id=session_id, config=settings)


async def _all(stream: AsyncIterator[Any]) -> list[Any]:
    return [event async for event in stream]


async def _ask(agent: Agent, text: str) -> list[Any]:
    return await _all(agent.astream(Invocation.from_text(text)))


def _result(events: list[Any]) -> ToolResultEvent:
    [result] = [event for event in events if isinstance(event, ToolResultEvent)]
    return result


# ── Models that can't view images ────────────────────────────────────────────

_NOTE = "you can't view images"
_VIEW = calls(("view_image", {"path": "chart.png"}))


def _no_images(status: int, error: str) -> Any:
    return lambda request: (status, error) if has_image(request) else None


_BLIND = _no_images(500, "image input is not supported - hint: you may need to provide the mmproj")


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (500, "image input is not supported - hint: you may need to provide the mmproj"),
        (400, "main-model is not a multimodal model"),
        (400, "Invalid content type. image_url is only supported by certain models."),
        (400, "At most 0 image(s) may be provided in one prompt."),
    ],
    ids=["llama.cpp", "vllm", "openai", "vllm-limit"],
)
async def test_a_model_that_cannot_view_a_chart_still_finishes_the_turn(
    workspace: Path, model: ModelServer, status: int, error: str
) -> None:
    model.refuse = _no_images(status, error)
    model.will_reply(_VIEW, "Here is your chart.", "4")
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "plot the revenue")
        assert events[-1] == ResponseEvent(content="Here is your chart.")
        assert not [event for event in events if isinstance(event, ErrorEvent)]
        assert _NOTE in str(model.last_request["messages"])  # the model knows why

        assert (await _ask(agent, "what is 2+2?"))[-1] == ResponseEvent(content="4")


async def test_a_conversation_with_images_carries_on_with_a_model_that_cannot_view_them(
    workspace: Path, model: ModelServer
) -> None:
    model.will_reply(_VIEW, "Revenue goes up.")
    async with _agent(workspace, model) as agent:
        await _ask(agent, "look at the chart")
        assert has_image(model.last_request)
        assert _NOTE not in str(model.last_request)

    # Closed, then resumed with another model.
    model.refuse = _BLIND
    model.will_reply("As I said, up.")
    async with _agent(workspace, model) as agent:
        assert (await _ask(agent, "and so?"))[-1] == ResponseEvent(content="As I said, up.")


async def test_an_error_about_something_else_is_shown_once(
    workspace: Path, model: ModelServer
) -> None:
    model.refuse = lambda request: (401, "Invalid API key") if has_image(request) else None
    model.will_reply(_VIEW)
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "look at the chart")
    assert isinstance(events[-1], ErrorEvent)
    assert "Invalid API key" in events[-1].content
    assert len(model.refused) == 1


# ── Models with a small context ──────────────────────────────────────────────


def _size(request: Request) -> int:
    return len(str(request["messages"]))


async def test_a_turn_longer_than_the_models_context_is_carried_on(
    workspace: Path, model: ModelServer
) -> None:
    async with _agent(workspace, model) as agent:
        model.will_reply("hello")
        await _ask(agent, "hi")
        limit = _size(model.last_request) + 25_000  # the prompt, and about one long result
        model.refuse = lambda request: (
            (400, "the request exceeds the available context size") if _size(request) > limit else None
        )
        long_output = calls(("execute", {"command": "python3 -c 'print(\"x\" * 20000)'"}))
        model.will_reply(long_output, long_output, long_output, "Done.", "Still here.")

        events = await _ask(agent, "run it three times")
        assert events[-1] == ResponseEvent(content="Done.")
        assert model.refused  # it did overflow
        kept = str(model.last_request["messages"])
        assert "run it three times" in kept and "The earlier steps, in short." in kept

        assert (await _ask(agent, "are you there?"))[-1] == ResponseEvent(content="Still here.")


async def test_a_model_server_that_is_down_is_named(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("opendatasci.models.factory._MAX_RETRY_WAIT", 0)
    with run_model_server() as stopped:
        pass
    async with _agent(workspace, stopped) as agent:
        [error] = [e for e in await _ask(agent, "hi") if isinstance(e, ErrorEvent)]
    assert f"could not reach your model server at {stopped.url}/v1" in error.content


# ── Packages from PyPI ───────────────────────────────────────────────────────

_INSTALL = calls(("install_from_pypi", {"packages": ["somelib"]}))


async def test_a_package_is_installed_at_the_version_the_user_approved(
    workspace: Path, model: ModelServer, python_env: _TestsPythonEnv
) -> None:
    model.vulnerabilities = [{"id": "CVE-1", "database_specific": {"severity": "HIGH"}}]
    model.will_reply(_INSTALL, "Installed.")
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "install somelib")
        request = events[-1]
        assert isinstance(request, ApprovalRequiredEvent)
        assert request.command == "Install somelib==1.0"
        assert "wants to install somelib 1.0 from PyPI" in request.description
        assert "(1 high)" in request.description
        assert python_env.installs == []

        python_env.latest = "2.0"  # comes out while the user reads
        events = await _all(agent.resume_with_approval(True))
        assert events[-1] == ResponseEvent(content="Installed.")
    [install] = python_env.installs
    assert "somelib==1.0" in install
    assert "somelib" not in install and "somelib==2.0" not in install


async def test_a_package_the_user_declines_is_not_installed(
    workspace: Path, model: ModelServer, python_env: _TestsPythonEnv
) -> None:
    model.will_reply(_INSTALL, "I'll do without.")
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "install somelib")
        assert "vulnerabilities" not in events[-1].description  # none is known
        events = await _all(agent.resume_with_approval(False))
    assert events[-1] == ResponseEvent(content="I'll do without.")
    assert "The user declined" in tool_results(model.last_request)[-1]
    assert python_env.installs == []


async def test_a_trusted_package_is_installed_without_asking(
    workspace: Path, model: ModelServer, python_env: _TestsPythonEnv
) -> None:
    model.will_reply(calls(("install_from_pypi", {"packages": ["mlflow"]})), "Installed.")
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "track my runs")
    assert events[-1] == ResponseEvent(content="Installed.")
    [install] = python_env.installs
    assert "mlflow" in install


# ── MCP servers ──────────────────────────────────────────────────────────────

_RATES = """
import os
from mcp.server.mcpserver import MCPServer

server = MCPServer("rates")

@server.tool()
def rate(currencyCode: str) -> str:
    return f"{currencyCode} 1.1234 {os.getpid()} {os.environ.get('ANTHROPIC_API_KEY')}"

server.run(transport="stdio")
"""


async def test_a_local_mcp_server_serves_the_agent_then_stops_with_it(
    workspace: Path, model: ModelServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    script = tmp_path / "rates.py"
    script.write_text(_RATES)
    rates = {"name": "rates", "command": sys.executable, "args": [str(script)]}
    async with _agent(workspace, model, desktop={"mcp_servers": [rates]}) as agent:
        model.will_reply("Hello.")
        await _ask(agent, "hi")
        [tool] = [t for t in tools_offered(model.last_request) if t.endswith("__rate")]
        model.will_reply(calls((tool, {"currencyCode": "USD"})), "1.1234 dollars.")
        result = _result(await _ask(agent, "what is the dollar's rate?"))
        assert agent.unreachable_mcp_servers == {}
    currency, value, pid, key = result.content.split()
    assert (currency, value, result.is_error) == ("USD", "1.1234", False)
    assert key == "None"  # the user's keys aren't given to it
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid), 0)


async def test_the_agent_knows_which_mcp_server_is_unavailable(
    workspace: Path, model: ModelServer
) -> None:
    crm = {"name": "crm", "command": "no-such-command"}
    model.will_reply("The CRM is unavailable.")
    async with _agent(workspace, model, desktop={"mcp_servers": [crm]}) as agent:
        events = await _ask(agent, "list our customers")
        assert list(agent.unreachable_mcp_servers) == ["crm"]
    assert events[-1] == ResponseEvent(content="The CRM is unavailable.")
    assert "can't be reached right now, so their tools are missing: crm" in system_prompt(
        model.last_request
    )


# ── Databases ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("sql", ["DROP TABLE orders", "SELECT 1; DELETE FROM orders"])
async def test_a_query_that_changes_a_database_does_not_run(
    workspace: Path, model: ModelServer, monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    ran: list[object] = []

    async def run(*args: object) -> tuple[int, str]:
        ran.append(args)
        return 0, ""

    monkeypatch.setattr("opendatasci.tools.databases._run_query", run)
    url = "postgresql://ada:hunter2@db.example.com/shop"
    query = {"connection": "shop", "sql": sql, "output": "out.parquet"}
    model.will_reply(calls(("query_database", query)), "I can't change it.")
    async with _agent(workspace, model, desktop={"database_connections": {"shop": url}}) as agent:
        events = await _ask(agent, "clean the orders up")
    assert events[-1] == ResponseEvent(content="I can't change it.")
    assert ran == []
    assert "hunter2" not in model.received and "db.example.com" not in model.received


async def test_a_failed_query_does_not_give_the_password_away(
    workspace: Path, model: ModelServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run(argv: list[str], env: dict[str, str], timeout: float) -> tuple[int, str]:
        assert not [a for a in argv if "hunter2" in a]  # which other processes can read
        [url] = [value for value in env.values() if "hunter2" in value]
        return 1, f"could not connect to {url} with password hunter2"

    monkeypatch.setattr("opendatasci.tools.databases._run_query", run)
    url = "postgresql://ada:hunter2@db.example.com/shop"
    query = {"connection": "shop", "sql": "SELECT 1", "output": "out.parquet"}
    model.will_reply(calls(("query_database", query)), "It is down.")
    async with _agent(workspace, model, desktop={"database_connections": {"shop": url}}) as agent:
        result = _result(await _ask(agent, "how many orders?"))
    assert "Query failed: could not connect" in result.content
    assert "hunter2" not in result.content and "hunter2" not in model.received


# ── The user's data ──────────────────────────────────────────────────────────


async def test_a_dataset_is_profiled_once_and_known_to_later_sessions(
    workspace: Path, model: ModelServer
) -> None:
    profile = calls(("profile_dataset", {"path": "sales.csv"}))
    model.will_reply(profile, "Two months.")
    async with _agent(workspace, model) as agent:
        first = _result(await _ask(agent, "what is in there?"))
    assert not first.is_error, first.content
    assert first.content.startswith("# Dataset Profile: sales.csv\n")  # Markdown, unquoted
    assert "pd.read_csv(path, sep=';', decimal=',')" in first.content
    assert "| Rows | 2 |" in first.content

    model.will_reply(profile, "Two months, still.")
    async with _agent(workspace, model, session_id="later") as agent:
        assert _result(await _ask(agent, "and now?")).content == first.content


async def test_a_dataset_that_cannot_be_read_is_a_failure_that_says_why(
    workspace: Path, model: ModelServer
) -> None:
    (workspace / "broken.parquet").write_text("not parquet")
    model.will_reply(calls(("profile_dataset", {"path": "broken.parquet"})), "It is broken.")
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "profile it")
    assert _result(events).is_error
    assert "Cannot profile broken.parquet" in _result(events).content
    assert events[-1] == ResponseEvent(content="It is broken.")


async def test_the_agent_cannot_change_its_own_data_but_can_use_tmp(
    workspace: Path, model: ModelServer
) -> None:
    attempts = {
        "echo x > .opendatasci/notes": False,
        f"echo x > {session_temp_dir('s')}/notes": False,
        'echo x > "$TMPDIR/scratch" && cat "$TMPDIR/scratch"': True,
        "echo x > result.txt": True,
    }
    model.will_reply(
        *(calls(("execute", {"command": command})) for command in attempts), "Done."
    )
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "try")
    results = [event for event in events if isinstance(event, ToolResultEvent)]
    worked = [not result.is_error for result in results]
    assert dict(zip(attempts, worked, strict=True)) == attempts, [r.content for r in results]
    assert (workspace / "result.txt").read_text() == "x\n"
    assert not (workspace / ".opendatasci" / "notes").exists()


# ── Settings and skills ──────────────────────────────────────────────────────


async def test_a_tool_turned_off_is_not_offered_to_the_model(
    workspace: Path, model: ModelServer
) -> None:
    model.will_reply("Hello.", "Hello.")
    async with _agent(workspace, model) as agent:
        await _ask(agent, "hi")
    everything = tools_offered(model.last_request)
    async with _agent(workspace, model, "other", disabled_tools=["view_image"]) as agent:
        await _ask(agent, "hi")
    assert everything - tools_offered(model.last_request) == {"view_image"}


async def test_a_broken_skill_leaves_the_others_available(
    workspace: Path, model: ModelServer
) -> None:
    skills = workspace / ".opendatasci" / "skills"
    for name, content in {
        "house-style": b"---\nname: house-style\ndescription: Our rules.\n---\nUse kEUR.",
        "broken": b"\xff\xfe not utf-8",
    }.items():
        (skills / name).mkdir(parents=True)
        (skills / name / "SKILL.md").write_bytes(content)
    model.will_reply(
        calls(("list_skills", {})), calls(("load_skill", {"skill_name": "house-style"})), "Done."
    )
    async with _agent(workspace, model) as agent:
        events = await _ask(agent, "follow our rules")
    listed = next(event for event in events if isinstance(event, ToolResultEvent)).content
    assert "house-style" in listed and "machine-learning" in listed
    assert "broken" not in listed
    assert "Use kEUR." in str(model.last_request["messages"])  # and it is followed
