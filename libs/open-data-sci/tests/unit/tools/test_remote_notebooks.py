"""Unit tests for opendatasci.tools.remote_notebooks."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from opendatasci.entities.modes import AgentMode
from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.remote_notebooks.base import (
    BaseRemoteNotebookManager,
    CellRecord,
    RemoteNotebook,
    RemoteNotebookError,
    RemoteRun,
    RemoteRunStatus,
)
from opendatasci.tasks.base import BackgroundTaskRecord, BackgroundTaskStatus
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager
from opendatasci.tools import remote_notebooks
from opendatasci.tools.factory import mode_tools
from opendatasci.tools.remote_notebooks import create_remote_notebook_tools
from opendatasci.workspace.desktop import DesktopWorkspace


def _run(status: str, *cells: CellRecord, error: str | None = None) -> RemoteRun:
    return RemoteRun(
        run_id="run1",
        notebook_id="nb1",
        status=RemoteRunStatus(status),
        cells=list(cells),
        error=error,
    )


class FakeManager(BaseRemoteNotebookManager):
    project = "project P"

    def __init__(self, *states: RemoteRun | Exception) -> None:
        self.states = list(states)
        self.started: list[tuple[str, bytes, dict[str, Any]]] = []
        self.stopped: list[str] = []
        self.uploaded: list[tuple[str, bytes]] = []
        self.names = ["Churn", "sales"]

    async def list_notebooks(self) -> list[RemoteNotebook]:
        return [RemoteNotebook(notebook_id=f"id-{name}", name=name) for name in self.names]

    async def upload_notebook(self, name: str, notebook: bytes) -> RemoteNotebook:
        self.uploaded.append((name, notebook))
        return RemoteNotebook(notebook_id="nb1", name=name)

    async def download_notebook(self, notebook_id: str) -> bytes:
        return b"theirs"

    async def start_run(self, name: str, notebook: bytes, **kwargs: Any) -> RemoteRun:
        self.started.append((name, notebook, kwargs))
        return _run("QUEUED")

    async def get_run(self, run_id: str) -> RemoteRun:
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        if isinstance(state, Exception):
            raise state
        return state

    async def stop_run(self, run_id: str) -> None:
        self.stopped.append(run_id)


class Setup:
    def __init__(self, tmp_path: Path, manager: FakeManager, approved: bool = True) -> None:
        self.approval = AsyncMock(spec=BaseHumanApprovalManager)
        self.approval.ask_for_approval.return_value = approved
        self.tasks = BackgroundTaskManager(
            DesktopBackgroundTaskDetailsStore(output_root=tmp_path / "out")
        )
        self.workspace = workspace = tmp_path / "ws"
        workspace.mkdir()
        (workspace / "train.ipynb").write_text("{}")
        self.tools = {
            tool.name: tool
            for tool in create_remote_notebook_tools(
                manager,
                workspace=DesktopWorkspace(workspace),
                background_task_manager=self.tasks,
                approval_manager=self.approval,
            )
        }

    async def call(self, name: str, **kwargs: Any) -> str:
        return str(await self.tools[name].ainvoke({"summary": "s", **kwargs}))

    async def task_end(self) -> BackgroundTaskRecord:
        async with asyncio.timeout(5):
            while True:
                [record] = await self.tasks.list_tasks()
                if record.status is not BackgroundTaskStatus.RUNNING:
                    return record
                await asyncio.sleep(0.01)


@pytest.fixture(autouse=True)
def _fast_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_notebooks, "_POLL_SECONDS", 0.001)
    monkeypatch.setattr(remote_notebooks, "_MAX_FAILED_CHECKS", 3)


async def test_the_user_sees_what_they_approve(tmp_path: Path) -> None:
    manager = FakeManager(_run("SUCCEEDED"))
    setup = Setup(tmp_path, manager)
    await setup.call(
        "run_remote_notebook",
        path="train.ipynb",
        instance_type="sc.m5.xlarge",
        timeout_minutes=120,
    )
    call = setup.approval.ask_for_approval.call_args
    for shown in ("train.ipynb", "project P", "sc.m5.xlarge", "120 minutes"):
        assert shown in call.args[0]
    assert "charges" in call.kwargs["heads_up"]
    options = {"instance_type": "sc.m5.xlarge", "timeout_minutes": 120}
    assert manager.started == [("train", b"{}", options)]


async def test_nothing_starts_when_the_user_declines(tmp_path: Path) -> None:
    manager = FakeManager(_run("SUCCEEDED"))
    setup = Setup(tmp_path, manager, approved=False)
    assert "declined" in await setup.call("run_remote_notebook", path="train.ipynb")
    assert manager.started == [] and await setup.tasks.list_tasks() == []


@pytest.mark.parametrize("path", ["missing.ipynb", "../train.ipynb", "data.csv"])
async def test_only_the_workspaces_notebooks_run(tmp_path: Path, path: str) -> None:
    setup = Setup(tmp_path, FakeManager(_run("SUCCEEDED")))
    await setup.call("run_remote_notebook", path=path)
    setup.approval.ask_for_approval.assert_not_called()


async def test_outputs_arrive_as_cells_finish_and_in_the_result(tmp_path: Path) -> None:
    one, two = CellRecord(cell=1, text="epoch 1"), CellRecord(cell=2, text="auc 0.9")
    offline = RemoteNotebookError("offline")  # a failed check or two changes nothing
    setup = Setup(
        tmp_path, FakeManager(offline, _run("RUNNING", one), offline, _run("SUCCEEDED", one, two))
    )
    assert "run1" in await setup.call("run_remote_notebook", path="train.ipynb")
    record = await setup.task_end()
    assert record.status is BackgroundTaskStatus.COMPLETED
    assert "epoch 1" in record.result and "auc 0.9" in record.result
    assert [entry.splitlines()[-1] for entry in record.activity] == [
        "RUNNING",
        "epoch 1",
        "SUCCEEDED",
        "auc 0.9",
    ]


async def test_a_failed_run_fails_the_task_with_its_error(tmp_path: Path) -> None:
    cell = CellRecord(cell=1, error="ZeroDivisionError: division by zero")
    setup = Setup(tmp_path, FakeManager(_run("FAILED", cell, error="Cell failed")))
    await setup.call("run_remote_notebook", path="train.ipynb")
    record = await setup.task_end()
    assert record.status is BackgroundTaskStatus.FAILED
    assert record.error and "Cell failed" in record.error and "ZeroDivisionError" in record.error


async def test_a_run_that_can_no_longer_be_checked_is_reported(tmp_path: Path) -> None:
    setup = Setup(tmp_path, FakeManager(RemoteNotebookError("token expired")))
    await setup.call("run_remote_notebook", path="train.ipynb")
    record = await setup.task_end()
    assert record.error and "run1" in record.error and "token expired" in record.error


async def test_stopping_the_task_stops_the_run(tmp_path: Path) -> None:
    manager = FakeManager(_run("RUNNING"))
    setup = Setup(tmp_path, manager)
    await setup.call("run_remote_notebook", path="train.ipynb")
    await asyncio.sleep(0.02)
    [record] = await setup.tasks.list_tasks()
    await setup.tasks.cancel_task(record.task_id)
    assert (await setup.task_end()).status is BackgroundTaskStatus.CANCELLED
    assert manager.stopped == ["run1"]


async def test_a_run_is_checked_and_stopped_by_id(tmp_path: Path) -> None:
    manager = FakeManager(_run("RUNNING", CellRecord(cell=1, text="hi")))
    setup = Setup(tmp_path, manager)
    assert "hi" in await setup.call("check_remote_notebook_run", run_id="run1")
    await setup.call("stop_remote_notebook_run", run_id="run1")
    assert manager.stopped == ["run1"]


@pytest.mark.parametrize("mode", [AgentMode.PLAN, AgentMode.SELF_REVIEW])
def test_no_run_starts_while_planning_or_reviewing(tmp_path: Path, mode: AgentMode) -> None:
    setup = Setup(tmp_path, FakeManager(_run("SUCCEEDED")))
    names = {tool.name for tool in mode_tools(list(setup.tools.values()), mode)}
    assert names == {
        "list_remote_notebooks",
        "download_remote_notebook",
        "check_remote_notebook_run",
        "stop_remote_notebook_run",
    }


def test_closing_the_app_stops_the_run(tmp_path: Path) -> None:
    manager = FakeManager(_run("RUNNING"))

    async def session() -> None:
        await Setup(tmp_path, manager).call("run_remote_notebook", path="train.ipynb")
        await asyncio.sleep(0.02)

    asyncio.run(session())
    assert manager.stopped == ["run1"]


async def test_the_projects_notebooks_are_listed_with_their_ids(tmp_path: Path) -> None:
    manager = FakeManager()
    setup = Setup(tmp_path, manager)
    assert await setup.call("list_remote_notebooks", name_contains="chu") == (
        "- Churn (ID id-Churn)"
    )
    manager.names = [f"n{i}" for i in range(60)]
    assert "10 more" in await setup.call("list_remote_notebooks")


async def test_a_download_never_overwrites_a_file(tmp_path: Path) -> None:
    setup = Setup(tmp_path, FakeManager())
    path = "opendatasci/notebooks/churn.ipynb"
    await setup.call("download_remote_notebook", notebook_id="a", path=path)
    assert (setup.workspace / path).read_bytes() == b"theirs"
    reply = await setup.call("download_remote_notebook", notebook_id="a", path="train.ipynb")
    assert "already exists" in reply
    assert (setup.workspace / "train.ipynb").read_text() == "{}"
    setup.approval.ask_for_approval.assert_not_called()


@pytest.mark.parametrize("approved", [True, False])
async def test_an_upload_needs_approval(tmp_path: Path, approved: bool) -> None:
    manager = FakeManager()
    setup = Setup(tmp_path, manager, approved=approved)
    await setup.call("upload_remote_notebook", path="train.ipynb")
    assert "train.ipynb" in setup.approval.ask_for_approval.call_args.args[0]
    assert manager.uploaded == ([("train", b"{}")] if approved else [])
