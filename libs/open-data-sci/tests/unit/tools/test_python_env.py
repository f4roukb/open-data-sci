"""Unit tests for opendatasci.tools.python_env — the install_from_pypi tool."""

from collections import Counter
from collections.abc import Sequence
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import START, StateGraph
from langgraph.types import Command

from opendatasci.agents.interrupts import ApprovalRequest, pending_request
from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager, HumanApprovalManager
from opendatasci.python_env.base import BasePythonEnv, PythonEnvSetupError
from opendatasci.python_env.requirements import UntrustedRequirementError
from opendatasci.python_env.vulnerabilities import Severity
from opendatasci.tools.python_env import InstallFromPyPITool, create_python_env_tools


def _python_env(
    install: AsyncMock, untrusted: Sequence[str] = (), versions: dict[str, str] | None = None
) -> MagicMock:
    python_env = MagicMock(spec=BasePythonEnv)
    python_env.resolve = AsyncMock(return_value=versions or {})
    python_env.untrusted_requirements.return_value = list(untrusted)
    python_env.install = install
    return python_env


def _user(approves: bool = True) -> MagicMock:
    user = MagicMock(spec=BaseHumanApprovalManager)
    user.ask_for_approval = AsyncMock(return_value=approves)
    return user


def _tool(
    python_env: BasePythonEnv,
    user: MagicMock | None = None,
    known: Counter[Severity] | None = Counter(),  # noqa: B008 - never changed
) -> InstallFromPyPITool:
    return InstallFromPyPITool(
        python_env=python_env,
        approval_manager=user or _user(),
        find_vulnerabilities=AsyncMock(return_value=known),
    )


async def _invoke(
    python_env: BasePythonEnv,
    packages: Sequence[str],
    user: MagicMock | None = None,
    known: Counter[Severity] | None = Counter(),  # noqa: B008 - never changed
) -> str:
    return await _tool(python_env, user, known).ainvoke(
        {"packages": list(packages), "summary": "Installing mlflow", "communication": "c"}
    )


def test_exposes_a_single_install_tool() -> None:
    (tool,) = create_python_env_tools(_python_env(AsyncMock()), _user())
    assert tool.name == "install_from_pypi"


async def test_installs_the_requested_packages() -> None:
    install = AsyncMock(return_value="Installed mlflow")
    user = _user()
    result = await _invoke(_python_env(install), ["mlflow>=3"], user)

    install.assert_awaited_once_with(["mlflow>=3"])
    user.ask_for_approval.assert_not_awaited()
    assert "Installed mlflow" in result


async def test_asks_about_the_untrusted_ones_at_the_versions_it_then_installs() -> None:
    install = AsyncMock(return_value="ok")
    env = _python_env(install, ["humanize[x]>=4"], {"humanize": "4.17.0", "mlflow": "3.1"})
    user = _user()
    await _invoke(env, ["mlflow", "humanize[x]>=4"], user)

    asked = user.ask_for_approval.await_args.kwargs
    assert asked == {
        "action": "Install humanize[x]==4.17.0",
        "description": "OpenDataSci wants to install humanize 4.17.0 from PyPI. Do you approve?",
    }
    install.assert_awaited_once_with(
        ["mlflow", "humanize[x]==4.17.0"], approved=["humanize[x]==4.17.0"]
    )


async def test_the_approved_version_is_installed_even_if_a_newer_one_comes_out() -> None:
    install = AsyncMock(return_value="ok")
    env = _python_env(install, ["foo"], {"foo": "1.0"})
    user = _user()
    tool = _tool(env, user)
    call = {"packages": ["foo"], "summary": "s"}
    # The graph pauses on the question, and runs the call again once it is answered.
    user.ask_for_approval.side_effect = [GraphInterrupt(), True, True]
    with pytest.raises(GraphInterrupt):
        await tool.ainvoke(call)
    env.resolve.return_value = {"foo": "2.0"}
    await tool.ainvoke(call)
    install.assert_awaited_once_with(["foo==1.0"], approved=["foo==1.0"])
    await tool.ainvoke(call)  # a new request is looked up anew
    assert install.await_args.args == (["foo==2.0"],)


@pytest.mark.parametrize("approves", [True, False])
async def test_pausing_a_real_graph_for_the_answer(approves: bool) -> None:
    install = AsyncMock(return_value="ok")
    env = _python_env(install, ["foo"], {"foo": "1.0"})
    llm = GenericFakeChatModel(messages=iter([]))
    with patch("opendatasci.human_inputs.human_approval.bind_structured_output"):
        (tool,) = create_python_env_tools(env, HumanApprovalManager(llm))
    lookup = AsyncMock(return_value=Counter({Severity.HIGH: 2}))
    tool.find_vulnerabilities = lookup  # type: ignore[attr-defined]  # InstallFromPyPITool

    async def call(_: dict[str, str]) -> dict[str, str]:
        return {"result": await tool.ainvoke({"packages": ["foo"], "summary": "s"})}

    builder = StateGraph(dict)
    builder.add_node("call", call)
    builder.add_edge(START, "call")
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}

    paused = await graph.ainvoke({}, config)
    request = pending_request(paused["__interrupt__"][0].value)
    assert isinstance(request, ApprovalRequest)
    assert request.command == "Install foo==1.0"
    assert "(2 high)" in request.description
    install.assert_not_awaited()

    env.resolve.return_value = {"foo": "2.0"}
    done = await graph.ainvoke(Command(resume=approves), config)
    lookup.assert_awaited_once_with("foo", "1.0")
    if approves:
        install.assert_awaited_once_with(["foo==1.0"], approved=["foo==1.0"])
    else:
        install.assert_not_awaited()
        assert "declined to install foo==1.0" in done["result"]


async def test_does_not_ask_when_no_version_can_be_installed() -> None:
    install, user = AsyncMock(), _user()
    env = _python_env(install, ["foo==99"])
    env.resolve.side_effect = PythonEnvSetupError("No solution found")
    assert "No solution found" in await _invoke(env, ["foo==99"], user)
    user.ask_for_approval.assert_not_awaited()
    install.assert_not_awaited()


async def _question(versions: dict[str, str], known: Counter[Severity] | None) -> str:
    user = _user()
    await _invoke(_python_env(AsyncMock(), [*versions], versions), [*versions], user, known)
    return user.ask_for_approval.await_args.kwargs["description"]


async def test_tells_the_user_the_vulnerabilities_of_the_version() -> None:
    known = Counter({Severity.HIGH: 5, Severity.CRITICAL: 1})
    assert await _question({"foo": "1.0"}, known) == (
        "OpenDataSci wants to install foo 1.0 from PyPI. This version has "
        "[known vulnerabilities](https://deps.dev/pypi/foo/1.0) (1 critical, 5 high). "
        "Do you approve?"
    )
    several = await _question({"foo": "1.0", "bar": "2.0"}, known)
    assert "install foo 1.0, bar 2.0 from PyPI. foo 1.0 has [known" in several


async def test_tells_the_user_when_vulnerabilities_cannot_be_checked() -> None:
    assert await _question({"foo": "1.0"}, None) == (
        "OpenDataSci wants to install foo 1.0 from PyPI. It couldn't confirm how many "
        "[critical or high CVEs](https://deps.dev/pypi/foo/1.0) this version has. "
        "Do you approve?"
    )


async def test_each_package_gets_its_own_vulnerabilities() -> None:
    user = _user()
    env = _python_env(AsyncMock(), ["a", "b", "c"], {"a": "1", "b": "2", "c": "3"})
    found = {"a": Counter({Severity.CRITICAL: 1}), "b": Counter[Severity](), "c": None}
    tool = _tool(env, user)
    tool.find_vulnerabilities = AsyncMock(side_effect=lambda name, _: found[name])
    await tool.ainvoke({"packages": ["a", "b", "c"], "summary": "s"})
    assert user.ask_for_approval.await_args.kwargs["description"] == (
        "OpenDataSci wants to install a 1, b 2, c 3 from PyPI. "
        "a 1 has [known vulnerabilities](https://deps.dev/pypi/a/1) (1 critical). "
        "It couldn't confirm how many [critical or high CVEs](https://deps.dev/pypi/c/3) c 3 has. "
        "Do you approve?"
    )


async def test_does_not_ask_about_what_is_installed_already() -> None:
    install, user = AsyncMock(), _user()
    assert await _invoke(_python_env(install, ["foo"]), ["foo"], user) == "Already installed."
    user.ask_for_approval.assert_not_awaited()
    install.assert_not_awaited()


async def test_nothing_is_installed_when_the_user_declines() -> None:
    install = AsyncMock()
    env = _python_env(install, ["humanize"], {"humanize": "4.17.0"})
    result = await _invoke(env, ["mlflow", "humanize"], _user(False))

    assert "declined to install humanize==4.17.0" in result
    install.assert_not_awaited()


async def test_reports_untrusted_packages_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=UntrustedRequirementError("Not allowed: 'evil'"))
    result = await _invoke(_python_env(install), ["evil"])

    assert "Not allowed: 'evil'" in result


async def test_reports_installer_failures_to_the_agent_instead_of_raising() -> None:
    install = AsyncMock(side_effect=PythonEnvSetupError("Failed to install packages:\nboom"))
    result = await _invoke(_python_env(install), ["mlflow"])

    assert "boom" in result


def test_description_points_to_the_skill_for_what_is_allowed() -> None:
    (tool,) = create_python_env_tools(_python_env(AsyncMock()), _user())
    assert "python-environment" in tool.description
