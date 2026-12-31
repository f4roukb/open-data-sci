"""The code in the guides, run as it is written against a real agent and a scripted model."""

import asyncio
import inspect
import json
import re
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from langgraph.checkpoint.memory import MemorySaver

from opendatasci import Agent, DesktopWorkspace, Invocation, create_desktop_agent
from opendatasci.agents import agents_factory
from opendatasci.communication import BaseCrossSessionCommunicationManager
from opendatasci.computer_use import App, BaseComputerUseManager
from opendatasci.configs import OpenDataSciMode
from opendatasci.context import BaseContextStore
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.inboxes import BaseInbox
from opendatasci.models.factory import create_model
from opendatasci.sandbox.desktop import DesktopSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.streaming import ApprovalRequiredEvent, InputRequiredEvent, ResponseEvent
from opendatasci.tasks import BackgroundTaskManager, BaseBackgroundTaskDetailsStore
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tools import ToolOutputQueue
from tests.component.model_server import ModelServer, calls, tool_results, tools_offered
from tests.component.test_sandbox_desktop_real import _srt_available

pytestmark = [
    pytest.mark.skipif(not _srt_available(), reason="needs the real sandbox"),
    # As in test_sandbox_desktop_real: the sandbox's proxies live on one event loop.
    pytest.mark.asyncio(loop_scope="module"),
    pytest.mark.usefixtures("python_env"),
]

_DOCS = Path(__file__).parents[2] / "docs"
_QUESTION = calls(
    ("ask_user_mcq", {"question": "Which?", "choice_a": "a", "choice_b": "b", "choice_c": "c"})
)
_INSTALL = calls(("install_from_pypi", {"packages": ["somelib"]}))
_COMMAND = calls(("execute", {"command": "echo hi"}))


def _code(page: str, defines: str) -> dict[str, Any]:
    """The names defined by the block of *page* that defines *defines*."""
    blocks = re.findall(r"^```python\n(.*?)^```", (_DOCS / page).read_text(), re.M | re.S)
    [code] = [block for block in blocks if f"def {defines}(" in block]
    names: dict[str, Any] = {}
    exec(code, names)
    return names


async def _all(stream: AsyncIterator[Any]) -> list[Any]:
    return [event async for event in stream]


async def _messages(agent: Agent) -> list[str]:
    return [turn.user_message for turn in (await agent.get_transcript()).turns]


async def test_the_quickstart_answers_every_pause_of_a_turn(
    workspace: Path, model: ModelServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    ask = _code("get-started/quickstart.md", "ask")["ask"]
    answers = iter(["revenue", "y"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    model.will_reply(_QUESTION, _INSTALL, "Done.")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        assert await ask(agent, "train a model") == "Done."
    assert next(answers, None) is None


async def test_an_unattended_turn_refuses_approvals_and_answers_questions(
    workspace: Path, model: ModelServer
) -> None:
    run = _code("guides/questions-and-approvals.md", "run_unattended")["run_unattended"]
    model.will_reply(_QUESTION, _INSTALL, "Done.")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        assert await run(agent, "train a model") == "Done."
    results = tool_results(model.last_request)
    assert "best judgment" in results[0]
    assert "The user declined" in results[1]


async def test_an_unattended_turn_that_fails_raises(workspace: Path, model: ModelServer) -> None:
    run = _code("guides/questions-and-approvals.md", "run_unattended")["run_unattended"]
    model.refuse = lambda _request: (400, "no credit left")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        with pytest.raises(RuntimeError, match="no credit left"):
            await run(agent, "train a model")


async def test_what_a_paused_conversation_waits_for(workspace: Path, model: ModelServer) -> None:
    waiting_for = _code("guides/questions-and-approvals.md", "waiting_for")["waiting_for"]
    model.will_reply(_QUESTION, "Done.")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        assert await waiting_for(agent) is None
        await _all(agent.astream(Invocation.from_text("go")))
        assert await waiting_for(agent) == "Which?"


def _agent_with(
    model: ModelServer,
    workspace: Path,
    tmp_path: Path,
    tools: list[Any],
    outputs: ToolOutputQueue | None = None,
) -> Agent:
    config = model.config()
    return Agent(
        workspace=DesktopWorkspace(workspace),
        session_id="s",
        tenant_id="me",
        context_store=DesktopContextStore(workspace),
        skill_store=DesktopSkillStore(mode=OpenDataSciMode.DESKTOP),
        background_task_manager=BackgroundTaskManager(
            DesktopBackgroundTaskDetailsStore(output_root=tmp_path)
        ),
        sandbox_factory=DesktopSandboxFactory(operating_system=config.operating_system),
        checkpointer=MemorySaver(),
        config=config,
        tools=tools,
        tool_outputs=outputs,
    )


async def test_a_tool_of_your_own_asks_the_user(
    workspace: Path, model: ModelServer, tmp_path: Path
) -> None:
    tool = _code("guides/questions-and-approvals.md", "publish_report")["publish_report"]
    call = calls(("publish_report", {}))
    call["tool_calls"][0]["function"]["arguments"] = json.dumps({"title": "Q3"})
    model.will_reply(call, "Done.")
    async with _agent_with(model, workspace, tmp_path, [tool]) as agent:
        events = await _all(agent.astream(Invocation.from_text("publish")))
        assert events[-1] == InputRequiredEvent(
            content="Which space?", choices=["Sales", "Finance"]
        )
        events = await _all(agent.resume_with_input("Finance"))
        assert isinstance(events[-1], ApprovalRequiredEvent)
        assert events[-1].command == "Publish 'Q3' in Finance"
        events = await _all(agent.resume_with_approval(True))
        assert events[-1] == ResponseEvent(content="Done.")
    assert tool_results(model.last_request) == ["Published in Finance."]


async def test_a_message_sent_while_the_agent_works_reaches_it(
    workspace: Path, model: ModelServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    guide = _code("guides/run-turns.md", "pull_user_messages")
    assert len(guide["outbox"]) == 1  # the example's own message
    model.will_reply(_COMMAND, "Done.")
    async with create_desktop_agent(
        workspace, config=model.config(), pull_user_messages=guide["pull_user_messages"]
    ) as agent:
        await _all(agent.astream(Invocation.from_text("summarise")))
    assert guide["outbox"] == []
    assert "Use the median, not the mean." in json.dumps(model.last_request["messages"])


async def test_a_turn_stopped_stays_and_one_undone_does_not(
    workspace: Path, model: ModelServer
) -> None:
    run_for = _code("guides/run-turns.md", "run_for")["run_for"]
    model.will_reply(calls(("execute", {"command": "sleep 30"})))
    async with create_desktop_agent(workspace, config=model.config()) as agent:

        async def turn() -> None:
            await _all(agent.astream(Invocation.from_text("train")))

        await asyncio.wait_for(run_for(2, turn()), timeout=20)
        assert await _messages(agent) == ["train"]
        await agent.rewind_turn()
        assert await _messages(agent) == []


async def test_the_last_conversation_is_found_and_shown_again(
    workspace: Path,
    model: ModelServer,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    guide = "guides/saved-conversations.md"
    open_latest = _code(guide, "open_latest")["open_latest"]
    show_conversation = _code(guide, "show_conversation")["show_conversation"]
    model.will_reply("Up 10%.")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        await _all(agent.astream(Invocation.from_text("How are sales?")))

    monkeypatch.setattr(agents_factory, "OpenDataSciConfig", model.config)
    async with await open_latest(str(workspace / "sales.csv")) as agent:
        await show_conversation(agent)
    assert "> How are sales?\nUp 10%." in capsys.readouterr().out


async def test_the_agent_asks_your_own_store_for_its_mcp_servers() -> None:
    store = _code("guides/mcp-servers.md", "list_servers")["CRMServerStore"]

    async def get_token() -> str:
        return "t1"

    [server] = await store(get_token).list_servers()
    assert server.headers == {"Authorization": "Bearer t1"}


async def test_your_user_is_told_which_mcp_server_is_down(
    workspace: Path, model: ModelServer, capsys: pytest.CaptureFixture[str]
) -> None:
    warn = _code("guides/mcp-servers.md", "warn")["warn"]
    crm = {"name": "crm", "command": "no-such-command"}
    config = model.config().updated({"desktop": {"mcp_servers": [crm]}})
    async with create_desktop_agent(workspace, config=config) as agent:
        warn(agent)
    assert "crm is unavailable: " in capsys.readouterr().out


async def test_a_line_is_added_unless_the_file_changes(tmp_path: Path) -> None:
    add_line = _code("guides/workspace.md", "add_line")["add_line"]
    (tmp_path / "notes.md").write_text("one\n")
    assert await add_line(tmp_path, "notes.md", "two")
    assert (tmp_path / "notes.md").read_text() == "one\ntwo\n"


async def test_a_command_runs_in_a_sandbox_of_your_own(workspace: Path) -> None:
    run = _code("guides/sandbox.md", "run")["run"]
    result = await run(workspace, "cat sales.csv")
    assert result.success and "jan;1,5" in result.stdout


async def test_a_site_is_blocked_until_you_allow_it(workspace: Path) -> None:
    guide = _code("guides/sandbox.md", "blocked_then_allowed")
    assert await guide["blocked_then_allowed"](workspace) == (["example.org"], [])


async def test_variables_are_kept_between_runs(workspace: Path) -> None:
    result = await _code("guides/sandbox.md", "add")["add"](workspace)
    assert result.outputs[0]["data"] == {"text/plain": "2"}


async def test_a_notebook_is_written_and_run_from_code(workspace: Path) -> None:
    count_rows = _code("guides/notebooks.md", "count_rows")["count_rows"]
    [output] = await count_rows(workspace)
    assert output["data"] == {"text/plain": "3"}
    assert (workspace / "opendatasci" / "notebooks" / "counts.ipynb").exists()


@pytest.mark.parametrize(
    ("page", "method", "name", "args"),
    [
        ("guides/workspace.md", "get_reference", "GCSWorkspace", ("bucket", "prefix")),
        ("guides/notebooks.md", "_new_kernel", "MyNotebookManager", ()),
        ("guides/sandbox.md", "create", "RemoteSandboxFactory", ()),
        ("guides/sandbox.md", "create", "RemoteSandbox", (None,)),
    ],
)
async def test_an_implementation_of_your_own_has_every_method(
    page: str, method: str, name: str, args: tuple[Any, ...]
) -> None:
    implementation = _code(page, method)[name]
    implementation(*args)  # not possible with an abstract method missing
    [base] = implementation.__bases__
    for each in vars(implementation):
        if inspect.isfunction(vars(implementation)[each]) and hasattr(base, each):
            if each != "__init__":
                expected = inspect.signature(getattr(base, each)).parameters
                assert list(inspect.signature(vars(implementation)[each]).parameters) == [*expected]


async def test_skills_of_your_own_store_are_offered() -> None:
    store = _code("guides/skills.md", "_list_skills")["MemorySkillStore"]
    text = "---\nname: churn\ndescription: How we measure churn.\n---\nAfter 90 days."
    skills = store({"churn": text})
    assert (await skills.list_skills())["churn"].description == "How we measure churn."
    assert (await skills.load("churn")).content.strip() == "After 90 days."
    assert await skills.load("other") is None


async def test_a_note_on_a_dataset_is_remembered_when_it_is_renamed(workspace: Path) -> None:
    add_note = _code("guides/memory.md", "add_note")["add_note"]
    assert "In thousands." in await add_note(workspace, "sales.csv", "In thousands.")
    (workspace / "sales.csv").rename(workspace / "revenue.csv")
    known = await add_note(workspace, "revenue.csv", "Checked.")
    assert "In thousands." in known and "Checked." in known


async def test_the_summaries_of_the_last_turns_are_readable(
    workspace: Path, model: ModelServer
) -> None:
    summaries = _code("guides/messages.md", "summaries")["summaries"]
    model.will_reply("Up 10%.", "Down.")
    async with create_desktop_agent(workspace, session_id="s", config=model.config()) as agent:
        await _all(agent.astream(Invocation.from_text("How are sales?")))
        await _all(agent.astream(Invocation.from_text("And costs?")))
        [summary] = await summaries(agent, "s")
    assert "How are sales?" in summary and "Up 10%." in summary


async def test_the_model_sees_an_image_of_your_tool(
    workspace: Path, model: ModelServer, tmp_path: Path
) -> None:
    create_show_logo = _code("guides/tool-outputs.md", "create_show_logo")["create_show_logo"]
    create_queue = _code("guides/tool-outputs.md", "create_queue")["create_queue"]
    outputs = create_queue(tmp_path, "a1")
    model.will_reply(calls(("show_logo", {})), "Blue.")
    async with _agent_with(
        model, workspace, tmp_path, [create_show_logo(outputs, workspace / "chart.png")], outputs
    ) as agent:
        events = await _all(agent.astream(Invocation.from_text("What colour is it?")))
    assert events[-1] == ResponseEvent(content="Blue.")
    assert "image/png;base64," in json.dumps(model.last_request["messages"][-1])


async def test_a_file_opens_in_its_default_app(tmp_path: Path) -> None:
    guide = _code("guides/computer-use.md", "open_in_default_app")
    app = App(id="editor", name="Editor", is_default=True)

    class Computer:
        async def list_apps(self, path: Path) -> list[App]:
            return [app]

        async def open_file(self, path: Path, app_id: str) -> App:
            assert app_id == "editor"
            return app

    guide["create_computer_use_manager"] = lambda *_: Computer()
    assert await guide["open_in_default_app"](tmp_path, tmp_path) == "Editor"


def _call(tool: str, **arguments: Any) -> dict[str, Any]:
    call = calls((tool, {}))
    call["tool_calls"][0]["function"]["arguments"] = json.dumps({"summary": "s", **arguments})
    return call


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(20):
        while not condition():
            await asyncio.sleep(0.05)


async def test_a_command_ends_before_the_agent_is_closed(
    workspace: Path, model: ModelServer, capsys: pytest.CaptureFixture[str]
) -> None:
    guide = "guides/background-tasks.md"
    wait_for_tasks = _code(guide, "wait_for_tasks")["wait_for_tasks"]
    print_tasks = _code(guide, "print_tasks")["print_tasks"]
    command = {"command": "sleep 1; echo trained", "request_approval": False}
    model.will_reply(_call("execute", run_mode="background", **command), "Started.")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        await _all(agent.astream(Invocation.from_text("train")))
        async with asyncio.timeout(20):
            await wait_for_tasks(agent)
            await wait_for_tasks(agent)  # nothing runs: it returns at once
        await print_tasks(agent)
    printed = capsys.readouterr().out
    assert "s: completed" in printed and "last output: trained" in printed


async def test_an_idle_agent_is_told_of_a_result(workspace: Path, model: ModelServer) -> None:
    guide = "guides/background-tasks.md"
    deliver_results = _code(guide, "deliver_results")["deliver_results"]
    refresh = _code(guide, "refresh_in_background")["refresh_in_background"]
    shown: list[Any] = []

    async def show(events: AsyncIterator[Any]) -> None:
        shown.extend(await _all(events))

    model.will_reply(_QUESTION, "Noted.", "The export is ready.")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        delivery = asyncio.create_task(deliver_results(agent, asyncio.Lock(), show))
        # While a question waits, the result does too: the agent reads it once answered.
        await _all(agent.astream(Invocation.from_text("go")))
        await refresh(agent)
        await asyncio.sleep(0.5)
        assert shown == []
        await _all(agent.resume_with_input("a"))
        assert "exports/orders.parquet" in json.dumps(model.last_request["messages"])
        # Idle, it gets a turn.
        await refresh(agent)
        await _until(lambda: bool(shown) and isinstance(shown[-1], ResponseEvent))
        assert shown[-1] == ResponseEvent(content="The export is ready.")
        delivery.cancel()


async def test_updates_outlive_the_manager(tmp_path: Path) -> None:
    create_manager = _code("guides/background-tasks.md", "create_manager")["create_manager"]

    async def work(_task_id: UUID) -> str:
        return "Done."

    manager = create_manager("docs-test", tmp_path)
    await manager.submit_task(work, "Work")
    async for _ in manager.listen_task_updates():
        break
    [update] = await create_manager("docs-test", tmp_path).pull_task_updates()
    assert update.result == "Done."


async def test_agents_write_to_each_other(workspace: Path, model: ModelServer) -> None:
    guide = "guides/agent-messaging.md"
    deliver_messages = _code(guide, "deliver_messages")["deliver_messages"]
    tell_the_others = _code(guide, "tell_the_others")["tell_the_others"]
    shown: list[Any] = []

    async def show(events: AsyncIterator[Any]) -> None:
        shown.extend(await _all(events))

    model.will_reply("Understood.")
    async with (
        create_desktop_agent(workspace, config=model.config()) as one,
        create_desktop_agent(workspace, config=model.config()) as other,
    ):
        delivery = asyncio.create_task(deliver_messages(other, asyncio.Lock(), show))
        assert await tell_the_others(one, "sales.csv is yours.") == [other.agent_id]
        await _until(lambda: bool(shown) and isinstance(shown[-1], ResponseEvent))
        delivery.cancel()
    assert f"Agent {one.agent_id} messaged you:" in json.dumps(model.last_request["messages"])


async def test_the_work_of_workers_is_shown(
    workspace: Path, model: ModelServer, capsys: pytest.CaptureFixture[str]
) -> None:
    show_workers = _code("guides/workers.md", "show_workers")["show_workers"]
    subtasks = [{"subtask": "Count the rows.", "summary": "Count rows"}]
    model.will_reply(_call("task", subtasks=subtasks), "3 rows.", "There are 3 rows.")
    async with create_desktop_agent(workspace, config=model.config()) as agent:
        for event in await _all(agent.astream(Invocation.from_text("count"))):
            show_workers(event)
    assert capsys.readouterr().out == "Worker 1: Count rows\nWorker 1: done\n"
    # The tools the guide says a worker has.
    page = (_DOCS / "guides" / "workers.md").read_text()
    documented = re.findall(r"^\| (`.*?) \|", page, re.M)
    assert tools_offered(model.accepted[1]) == set(re.findall(r"`(\w+)`", " ".join(documented)))


async def test_a_worker_runs_without_an_agent(model: ModelServer) -> None:
    convert = _code("guides/workers.md", "convert")["convert"]
    call = calls(("exchange_rate", {}))
    call["tool_calls"][0]["function"]["arguments"] = json.dumps({"currency": "USD"})
    model.will_reply(call, "9 euros.")
    config = model.config()
    assert await convert(create_model(config), config.provider, "10 USD") == "9 euros."
    assert tool_results(model.last_request) == ["0.9"]


async def test_a_command_of_your_tool_needs_approval(
    workspace: Path, model: ModelServer, tmp_path: Path
) -> None:
    create_dvc = _code("guides/questions-and-approvals.md", "create_dvc")["create_dvc"]
    call = calls(("dvc", {}))
    call["tool_calls"][0]["function"]["arguments"] = json.dumps({"arguments": "push"})
    model.will_reply(call, "Not pushed.")
    dvc = create_dvc(create_model(model.config()))
    async with _agent_with(model, workspace, tmp_path, [dvc]) as agent:
        events = await _all(agent.astream(Invocation.from_text("push the data")))
        assert isinstance(events[-1], ApprovalRequiredEvent)
        assert events[-1].command == "dvc push"
        await _all(agent.resume_with_approval(False))
    assert tool_results(model.last_request) == ["The user declined."]


@pytest.mark.parametrize(
    ("page", "base"),
    [
        ("memory.md", BaseContextStore),
        ("computer-use.md", BaseComputerUseManager),
        ("background-tasks.md", BaseInbox),
        ("background-tasks.md", BaseBackgroundTaskDetailsStore),
        ("agent-messaging.md", BaseCrossSessionCommunicationManager),
    ],
)
async def test_the_methods_to_write_are_all_listed(page: str, base: type) -> None:
    rows = [r for r in (_DOCS / "guides" / page).read_text().splitlines() if r.startswith("| `")]
    listed = set(re.findall(r"`(\w+)`", " ".join(rows)))
    assert base.__abstractmethods__ <= listed  # type: ignore[attr-defined]


async def test_tokens_are_counted_once() -> None:
    from opendatasci.streaming import UsageEvent

    tokens_used = _code("guides/events.md", "tokens_used")["tokens_used"]
    estimate = UsageEvent(input_tokens=100, output_tokens=5)
    final = UsageEvent(
        input_tokens=100, output_tokens=20, cache_read_tokens=0, cache_creation_tokens=0
    )
    assert tokens_used([estimate, final, final]) == (200, 40)
