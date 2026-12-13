"""Notebook tools: the agent's view of BaseIPythonNotebookManager."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.tasks.base import BackgroundTaskManagerBase, RunMode
from opendatasci.tools.notebooks import (
    NOTEBOOK_TOOL_NAMES,
    create_notebook_tools,
    format_outputs,
)
from tests.unit.notebooks.test_desktop import FakeKernels

_SAY = {"summary": "s", "communication": "c"}


@pytest.fixture
def manager(tmp_path: Path) -> FakeKernels:
    return FakeKernels(tmp_path)


@pytest.fixture
def approval() -> AsyncMock:
    approval = AsyncMock(spec=HumanApprovalBaseManager)
    approval.ask_for_command_approval.return_value = True
    return approval


@pytest.fixture
def tasks() -> AsyncMock:
    tasks = AsyncMock(spec=BackgroundTaskManagerBase)
    tasks.submit_task.return_value = "t-1"
    return tasks


@pytest.fixture
def tools(manager: FakeKernels, approval: AsyncMock, tasks: AsyncMock) -> dict[str, Any]:
    made = create_notebook_tools(manager, background_task_manager=tasks, approval_manager=approval)
    return {tool.name: tool for tool in made}


async def _call(tools: dict[str, Any], name: str, **args: Any) -> str:
    result: str = await tools[name].ainvoke({**args, **_SAY})
    return result


def test_the_tool_set() -> None:
    assert sorted(NOTEBOOK_TOOL_NAMES) == [
        "clear_cell_output",
        "delete_cell",
        "edit_cell",
        "grep_notebook",
        "list_notebooks",
        "move_cell",
        "read_cell",
        "restart_kernel",
        "run_cell",
    ]


class TestFormatOutputs:
    def test_text_figures_and_errors(self) -> None:
        assert format_outputs(
            [
                {"output_type": "stream", "name": "stdout", "text": "hi\n"},
                {
                    "output_type": "execute_result",
                    "execution_count": 1,
                    "data": {"text/plain": "42"},
                    "metadata": {},
                },
                {
                    "output_type": "display_data",
                    "data": {"image/png": "iVBOR", "text/plain": "<Figure>"},
                    "metadata": {},
                },
                {
                    "output_type": "error",
                    "ename": "ValueError",
                    "evalue": "bad",
                    "traceback": ["Traceback...", "ValueError: bad"],
                },
            ]
        ) == ("hi\n42\n[image/png figure, saved in the notebook]\nTraceback...\nValueError: bad")

    def test_nothing(self) -> None:
        assert format_outputs([]) == "(no output)"


class TestEditing:
    async def test_edit_list_grep_read_delete(self, tools: dict[str, Any]) -> None:
        created = await _call(tools, "edit_cell", notebook="churn", source="import pandas as pd")
        cell_id = created.split("`")[1]
        assert created == f"Cell `{cell_id}` saved in churn.ipynb."
        await _call(tools, "edit_cell", notebook="churn", source="# Churn", cell_type="markdown")

        assert await _call(tools, "list_notebooks") == (
            f"churn.ipynb\n  `{cell_id}` code: import pandas as pd\n  `"
            + (await tools["list_notebooks"].manager.read_notebook("churn")).cells[1].id
            + "` markdown: # Churn"
        )
        assert await _call(tools, "grep_notebook", notebook="churn", pattern="PANDAS") == (
            "No match."
        )
        assert await _call(
            tools, "grep_notebook", notebook="churn", pattern="PANDAS", ignore_case=True
        ) == (f"`{cell_id}` line 1: import pandas as pd")
        assert await _call(tools, "read_cell", notebook="churn", cell_id=cell_id) == (
            f"Cell `{cell_id}` (code, not run):\nimport pandas as pd"
        )
        assert await _call(tools, "delete_cell", notebook="churn", cell_id=cell_id) == (
            f"Cell `{cell_id}` deleted from churn.ipynb."
        )

    async def test_move_a_cell(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        a = (await _call(tools, "edit_cell", notebook="a", source="1")).split("`")[1]
        b = (await _call(tools, "edit_cell", notebook="a", source="2")).split("`")[1]
        assert await _call(tools, "move_cell", notebook="a", cell_to_move_id=b) == (
            f"Moved cell `{b}` to the top of a.ipynb."
        )
        assert await _call(
            tools, "move_cell", notebook="a", cell_to_move_id=b, after_cell_id=a
        ) == (f"Moved cell `{b}` after cell `{a}` in a.ipynb.")
        assert [c.id for c in (await manager.read_notebook("a")).cells] == [a, b]

    async def test_clear_outputs(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        a = (await _call(tools, "edit_cell", notebook="a", source="1")).split("`")[1]
        b = (await _call(tools, "edit_cell", notebook="a", source="2")).split("`")[1]
        await _call(tools, "run_cell", notebook="a", cell_id=a)
        await _call(tools, "run_cell", notebook="a", cell_id=b)
        assert await _call(tools, "clear_cell_output", notebook="a", cell_id=a) == (
            f"Cleared the outputs of cell `{a}` in a.ipynb."
        )
        assert [c.outputs != [] for c in (await manager.read_notebook("a")).cells] == [
            False,
            True,
        ]
        assert await _call(tools, "clear_cell_output", notebook="a") == (
            "Cleared the outputs of every cell in a.ipynb."
        )
        assert [c.outputs for c in (await manager.read_notebook("a")).cells] == [[], []]

    async def test_no_notebooks_yet(self, tools: dict[str, Any]) -> None:
        assert await _call(tools, "list_notebooks") == "No notebooks yet."

    async def test_mistakes_are_explained(self, tools: dict[str, Any]) -> None:
        assert await _call(tools, "read_cell", notebook="nope", cell_id="x") == (
            "No notebook 'nope.ipynb'."
        )
        await _call(tools, "edit_cell", notebook="a", source="1")
        assert await _call(tools, "delete_cell", notebook="a", cell_id="x") == (
            "No cell 'x' in this notebook."
        )
        assert await _call(tools, "move_cell", notebook="a", cell_to_move_id="x") == (
            "No cell 'x' in this notebook."
        )
        assert await _call(tools, "clear_cell_output", notebook="a", cell_id="x") == (
            "No cell 'x' in this notebook."
        )
        assert "Invalid notebook name" in await _call(
            tools, "edit_cell", notebook="../a", source="1"
        )
        assert "Invalid pattern" in await _call(tools, "grep_notebook", notebook="a", pattern="(")


class TestRunning:
    async def test_runs_in_the_foreground(
        self, tools: dict[str, Any], manager: FakeKernels
    ) -> None:
        cell_id = (await _call(tools, "edit_cell", notebook="a", source="x = 1")).split("`")[1]
        assert await _call(tools, "run_cell", notebook="a", cell_id=cell_id) == (
            f"Cell `{cell_id}` ran [1]:\nran x = 1\n"
        )
        assert await _call(tools, "read_cell", notebook="a", cell_id=cell_id) == (
            f"Cell `{cell_id}` (code, ran [1]):\nx = 1\n\nOutputs:\nran x = 1\n"
        )

    async def test_runs_only_once_approved_when_asked(
        self, tools: dict[str, Any], manager: FakeKernels, approval: AsyncMock
    ) -> None:
        cell_id = (await _call(tools, "edit_cell", notebook="a", source="rm()")).split("`")[1]
        approval.ask_for_command_approval.return_value = False
        declined = await _call(
            tools, "run_cell", notebook="a", cell_id=cell_id, request_approval=True
        )
        assert declined.startswith("The user declined to run this cell.")
        approval.ask_for_command_approval.assert_awaited_once_with("rm()")
        assert "a.ipynb" not in manager.kernels

    async def test_runs_in_the_background(
        self, tools: dict[str, Any], manager: FakeKernels, tasks: AsyncMock
    ) -> None:
        cell_id = (await _call(tools, "edit_cell", notebook="a", source="fit()")).split("`")[1]
        scheduled = await _call(
            tools, "run_cell", notebook="a", cell_id=cell_id, run_mode=RunMode.BACKGROUND
        )
        assert scheduled.startswith("Scheduled background task_id=t-1")
        [work] = tasks.submit_task.await_args.args
        assert await work("t-1") == f"Cell `{cell_id}` ran [1]:\nran fit()\n"

    async def test_restart(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        cell_id = (await _call(tools, "edit_cell", notebook="a", source="1")).split("`")[1]
        await _call(tools, "run_cell", notebook="a", cell_id=cell_id)
        assert await _call(tools, "restart_kernel", notebook="a") == (
            "Restarted the kernel of a.ipynb: its variables are gone."
        )
        assert manager.kernels["a.ipynb"].restarts == 1
