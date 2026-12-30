"""Component-test conftest: shared fixtures.

Component tests exercise the TUI service layer with a *real* ``Agent``
wired together, but with external boundaries (LLM API, sandbox) replaced by
lightweight stubs.  The agent is wrapped in the production
``OpenDataSciTuiService`` exactly as the controller wires it at boot.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Iterator, Mapping, Sequence
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from PIL import Image

from opendatasci._tui.service import OpenDataSciTuiService
from opendatasci._utils.fs_utils import session_temp_dir
from opendatasci.agents import agents_factory
from opendatasci.agents.agents import Agent
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.python_env import vulnerabilities
from opendatasci.python_env.desktop import CommandResult, DesktopPythonEnv, LineCallback
from opendatasci.sandbox import desktop as desktop_module
from opendatasci.sandbox.base import (
    BaseStatelessSandbox,
    BaseStatelessSandboxFactory,
    SandboxExecResult,
)
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.factory import create_agent_tools
from opendatasci.workspace.desktop import DesktopWorkspace
from tests.component.model_server import ModelServer, run_model_server

# ---------------------------------------------------------------------------
# Workspace fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def data_file(tmp_path):
    """A single CSV file, used as a single-file workspace source."""
    f = tmp_path / "sales.csv"
    f.write_text("product,revenue\nA,100\nB,200\n")
    return f


@pytest.fixture
def data_dir(tmp_path):
    """A directory with two CSV files, simulating a multi-file workspace."""
    (tmp_path / "sales.csv").write_text("product,revenue\nA,100\n")
    (tmp_path / "costs.csv").write_text("category,cost\nX,50\n")
    return tmp_path


# ---------------------------------------------------------------------------
# Sandbox stub
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_sandbox():
    """Minimal Sandbox stub that satisfies the agent interface without OS sandbox binaries."""
    sb = MagicMock(spec=BaseStatelessSandbox)
    sb.execute_python = AsyncMock(
        return_value=SandboxExecResult(
            success=True,
            output=None,
            stdout="",
            error=None,
            code="",
        )
    )
    sb.execute_command = AsyncMock(
        return_value=SandboxExecResult(
            success=True,
            output=None,
            stdout="",
            error=None,
            code="",
        )
    )
    sb.close = AsyncMock()
    sb.reset = MagicMock()
    return sb


class _StubSandboxFactory(BaseStatelessSandboxFactory):
    """Yields a pre-built sandbox stub from its async-context ``create``."""

    def __init__(self, sandbox: BaseStatelessSandbox) -> None:
        self._sandbox = sandbox

    def create(self, workspace: str | None = None, *, session_temp_dir: Path | None = None):
        sandbox = self._sandbox

        @asynccontextmanager
        async def _cm() -> AsyncIterator[BaseStatelessSandbox]:
            try:
                yield sandbox
            finally:
                await sandbox.close()

        return _cm()


# ---------------------------------------------------------------------------
# LLM stub
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_llm():
    """Fake LLM whose bind_tools() returns itself and whose ainvoke() returns a plain AIMessage."""
    llm = MagicMock()
    llm.bind_tools = MagicMock(return_value=llm)
    llm.ainvoke = AsyncMock(return_value=AIMessage(content="Analysis complete."))
    return llm


# ---------------------------------------------------------------------------
# Scripted real-graph chat model
# ---------------------------------------------------------------------------


class _ScriptedChatModel(GenericFakeChatModel):
    """``GenericFakeChatModel`` extended for OpenDataSci compatibility.

    * ``bind_tools`` is a no-op that returns ``self`` so ``Agent.__init__``
      can call ``llm.bind_tools(tools)`` without ``NotImplementedError``.
    * ``_stream`` is overridden so that scripted messages carrying ``tool_calls``
      but empty content still yield exactly one ``ChatGenerationChunk``. The
      base implementation only chunks ``content`` and ``additional_kwargs``,
      so a tool-call-only message would yield zero chunks and crash
      ``astream_events`` with "No generations found in stream."
    """

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):  # type: ignore[override]
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        import json

        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        chat_result = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        message = chat_result.generations[0].message
        tool_call_chunks = [
            {
                "name": tc["name"],
                "args": json.dumps(tc["args"]),
                "id": tc.get("id"),
                "index": i,
            }
            for i, tc in enumerate(getattr(message, "tool_calls", []) or [])
        ]
        chunk = ChatGenerationChunk(
            message=AIMessageChunk(
                content=message.content,
                id=message.id,
                tool_call_chunks=tool_call_chunks,
            )
        )
        if run_manager and isinstance(message.content, str) and message.content:
            run_manager.on_llm_new_token(message.content, chunk=chunk)
        yield chunk


# ---------------------------------------------------------------------------
# Config fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def datasci_config() -> OpenDataSciConfig:
    return OpenDataSciConfig(provider="anthropic", model="claude-sonnet-5-5")


# ---------------------------------------------------------------------------
# Service builder
# ---------------------------------------------------------------------------


async def _build_entered_service(
    llm: Any,
    sandbox: BaseStatelessSandbox,
    path: str,
    config: OpenDataSciConfig,
    worker_llm: Any = None,
) -> tuple[OpenDataSciTuiService, Agent]:
    """Build a real ``Agent`` driven by *llm* and wrap it in the TUI service.

    The agent's external boundaries are mocked: ``create_model`` returns *llm*,
    ``create_secondary_model`` returns ``None`` (no summarizer), ``with_retry``
    is identity, and the command-approval model is a stub.  Workers run on
    *worker_llm* (one that answers nothing when omitted).  Tools are built explicitly
    (with a sandbox factory, context store, and session id) so worker spawning
    and plan-mode persistence work end-to-end.
    """
    workspace = DesktopWorkspace(path)
    workspace_path = Path(workspace.get_reference())
    factory = _StubSandboxFactory(sandbox)
    context_store = DesktopContextStore(workspace_path)
    skill_store = DesktopSkillStore()
    task_manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
    session_id = "testsess"

    coding_llm = MagicMock()
    coding_llm.with_structured_output = MagicMock(return_value=AsyncMock())

    tool_outputs = ToolOutputQueue()
    tools = create_agent_tools(
        workspace,
        sandbox,
        context_store,
        sandbox_factory=factory,
        skill_store=skill_store,
        background_task_manager=task_manager,
        tool_outputs=tool_outputs,
        session_temp_dir=session_temp_dir(session_id),
        llm=worker_llm or _ScriptedChatModel(messages=iter([])),
        secondary_llm=coding_llm,
        datasci_config=config,
    )

    with (
        patch("opendatasci.agents.agents.create_model", return_value=llm),
        patch("opendatasci.agents.agents.create_secondary_model", return_value=None),
        patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
    ):
        agent = Agent(
            workspace=workspace,
            session_id=session_id,
            tenant_id="test-tenant",
            context_store=context_store,
            skill_store=skill_store,
            sandbox_factory=factory,
            background_task_manager=task_manager,
            checkpointer=MemorySaver(),
            config=config,
            tools=tools,
            tool_outputs=tool_outputs,
        )
        await agent.__aenter__()

    service = OpenDataSciTuiService(
        agent=agent,
        workspace_path=workspace_path,
    )
    return service, agent


@pytest.fixture
async def loaded_opendatasci_service(mock_sandbox, mock_llm, datasci_config, data_file):
    """A TUI service backed by a real agent driven by the deterministic mock LLM."""
    service, agent = await _build_entered_service(
        mock_llm, mock_sandbox, str(data_file), datasci_config
    )
    try:
        yield service
    finally:
        await agent.__aexit__(None, None, None)


@pytest.fixture
async def make_scripted_service(mock_sandbox, datasci_config):
    """Factory: build a TUI service driven by a scripted real chat model.

    Tracks created agents and tears them down at the end of the test.
    """
    agents: list[Agent] = []

    async def _build(
        scripted_messages: Iterable[AIMessage],
        path: str,
        worker_messages: Iterable[AIMessage] = (),
    ) -> OpenDataSciTuiService:
        llm = _ScriptedChatModel(messages=iter(list(scripted_messages)))
        worker_llm = _ScriptedChatModel(messages=iter(list(worker_messages)))
        service, agent = await _build_entered_service(
            llm, mock_sandbox, path, datasci_config, worker_llm
        )
        agents.append(agent)
        return service

    yield _build

    for agent in agents:
        await agent.__aexit__(None, None, None)


@pytest.fixture
async def loaded_scripted_service(make_scripted_service, data_file):
    """Factory returning a *loaded* TUI service driven by scripted AIMessages."""

    async def _load(
        scripted_messages: Iterable[AIMessage], worker_messages: Iterable[AIMessage] = ()
    ) -> OpenDataSciTuiService:
        return await make_scripted_service(scripted_messages, str(data_file), worker_messages)

    return _load


# ---------------------------------------------------------------------------
# The real desktop agent, against a scripted model server
# ---------------------------------------------------------------------------


class ReadyPythonEnv(DesktopPythonEnv):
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
        self.latest = "1.0"  # the version of every package that PyPI has
        self.installs: list[list[str]] = []

    async def is_ready(self) -> bool:
        return True

    async def _uv(
        self, argv: Sequence[str], env: Mapping[str, str], on_line: LineCallback | None
    ) -> CommandResult:
        if "--dry-run" not in argv:
            self.installs.append(list(argv))
        return CommandResult(0, f"Resolved 1 package in 2ms\n + somelib=={self.latest}\n")


@pytest.fixture
def python_env(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> ReadyPythonEnv:
    """What ``create_desktop_agent`` runs code in; the user's home and the domains
    code may reach are the test's own too."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
    monkeypatch.setattr(desktop_module, "_allowed_domains", [])
    env = ReadyPythonEnv()
    monkeypatch.setattr(agents_factory, "create_desktop_python_env", lambda **_: env)
    return env


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModelServer]:
    with run_model_server() as server:
        monkeypatch.setattr(vulnerabilities, "_OSV_QUERY_URL", f"{server.url}/osv")
        yield server


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A folder with a European CSV export and a chart."""
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "sales.csv").write_text("month;revenue\njan;1,5\nfeb;2,5\n")
    Image.new("RGB", (40, 30), "white").save(folder / "chart.png")
    return folder
