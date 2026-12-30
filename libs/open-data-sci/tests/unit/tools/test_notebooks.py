"""Notebook tools: the agent's view of BaseNotebookManager."""

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.tasks.base import BaseBackgroundTaskManager, RunMode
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
    approval = AsyncMock(spec=BaseHumanApprovalManager)
    approval.ask_for_command_approval.return_value = True
    approval.ask_for_approval.return_value = True
    return approval


@pytest.fixture
def tasks() -> AsyncMock:
    tasks = AsyncMock(spec=BaseBackgroundTaskManager)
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
        "clear_notebook_outputs",
        "delete_notebook_cell",
        "edit_notebook_cell",
        "execute_notebook_cell",
        "grep_notebook",
        "interrupt_notebook_kernel",
        "list_notebooks",
        "modify_notebook_cell_type",
        "move_notebook_cell",
        "read_notebook",
        "read_notebook_cell",
        "restart_notebook_kernel",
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
        created = await _call(
            tools, "edit_notebook_cell", notebook="churn", source="import pandas as pd"
        )
        cell_id = created.split("`")[1]
        assert created == f"Cell `{cell_id}` saved in churn.ipynb."
        await _call(
            tools, "edit_notebook_cell", notebook="churn", source="# Churn", cell_type="markdown"
        )

        assert await _call(tools, "list_notebooks") == (
            f"churn.ipynb\n  `{cell_id}` python: import pandas as pd\n  `"
            + (await tools["list_notebooks"].manager.read_notebook("churn")).cells[1].id
            + "` markdown: # Churn"
        )
        assert await _call(tools, "grep_notebook", notebook="churn", pattern="PANDAS") == (
            "No match."
        )
        assert await _call(
            tools, "grep_notebook", notebook="churn", pattern="PANDAS", ignore_case=True
        ) == (f"`{cell_id}` line 1: import pandas as pd")
        assert await _call(tools, "read_notebook_cell", notebook="churn", cell_id=cell_id) == (
            f"Cell `{cell_id}` (python, not run):\nimport pandas as pd"
        )
        assert await _call(tools, "delete_notebook_cell", notebook="churn", cell_id=cell_id) == (
            f"Cell `{cell_id}` deleted from churn.ipynb."
        )

    async def test_deleting_a_cell_needs_the_users_approval_by_default(
        self, tools: dict[str, Any], manager: FakeKernels, approval: AsyncMock
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="x = 1")).split(
            "`"
        )[1]
        approval.ask_for_approval.return_value = False
        assert await _call(tools, "delete_notebook_cell", notebook="a", cell_id=cell_id) == (
            "The user declined to delete this cell: keep it, or ask the user what they want."
        )
        approval.ask_for_approval.assert_awaited_once_with(
            "x = 1",
            "The agent wants to delete this cell of a.ipynb.",
            heads_up="The cell's source and outputs will be lost.",
        )
        assert len((await manager.read_notebook("a")).cells) == 1

    async def test_deleting_a_cell_the_user_asked_to_delete(
        self, tools: dict[str, Any], manager: FakeKernels, approval: AsyncMock
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="x = 1")).split(
            "`"
        )[1]
        assert await _call(
            tools, "delete_notebook_cell", notebook="a", cell_id=cell_id, request_approval=False
        ) == (f"Cell `{cell_id}` deleted from a.ipynb.")
        approval.ask_for_approval.assert_not_awaited()
        assert (await manager.read_notebook("a")).cells == []

    async def test_move_a_cell(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        a = (await _call(tools, "edit_notebook_cell", notebook="a", source="1")).split("`")[1]
        b = (await _call(tools, "edit_notebook_cell", notebook="a", source="2")).split("`")[1]
        assert await _call(tools, "move_notebook_cell", notebook="a", cell_to_move_id=b) == (
            f"Moved cell `{b}` to the top of a.ipynb."
        )
        assert await _call(
            tools, "move_notebook_cell", notebook="a", cell_to_move_id=b, after_cell_id=a
        ) == (f"Moved cell `{b}` after cell `{a}` in a.ipynb.")
        assert [c.id for c in (await manager.read_notebook("a")).cells] == [a, b]

    async def test_clear_outputs(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        a = (await _call(tools, "edit_notebook_cell", notebook="a", source="1")).split("`")[1]
        b = (await _call(tools, "edit_notebook_cell", notebook="a", source="2")).split("`")[1]
        await _call(tools, "execute_notebook_cell", notebook="a", cell_id=a)
        await _call(tools, "execute_notebook_cell", notebook="a", cell_id=b)
        assert await _call(tools, "clear_notebook_outputs", notebook="a", cell_id=a) == (
            f"Cleared the outputs of cell `{a}` in a.ipynb."
        )
        assert [c.outputs != [] for c in (await manager.read_notebook("a")).cells] == [
            False,
            True,
        ]
        assert await _call(tools, "clear_notebook_outputs", notebook="a") == (
            "Cleared the outputs of every cell in a.ipynb."
        )
        assert [c.outputs for c in (await manager.read_notebook("a")).cells] == [[], []]

    async def test_no_notebooks_yet(self, tools: dict[str, Any]) -> None:
        assert await _call(tools, "list_notebooks") == "No notebooks yet."

    async def test_mistakes_are_explained(self, tools: dict[str, Any]) -> None:
        assert await _call(tools, "read_notebook_cell", notebook="nope", cell_id="x") == (
            "No notebook 'nope.ipynb'."
        )
        await _call(tools, "edit_notebook_cell", notebook="a", source="1")
        assert await _call(tools, "read_notebook_cell", notebook="a", cell_id="x") == (
            "No cell 'x' in this notebook."
        )
        assert await _call(tools, "move_notebook_cell", notebook="a", cell_to_move_id="x") == (
            "No cell 'x' in this notebook."
        )
        assert await _call(tools, "clear_notebook_outputs", notebook="a", cell_id="x") == (
            "No cell 'x' in this notebook."
        )
        assert "Invalid notebook name" in await _call(
            tools, "edit_notebook_cell", notebook="../a", source="1"
        )
        assert "Invalid pattern" in await _call(tools, "grep_notebook", notebook="a", pattern="(")


_ACTIONS_ON_A_CELL = [
    ("edit_notebook_cell", {"source": "2"}),
    ("delete_notebook_cell", {}),
    ("execute_notebook_cell", {}),
]


class TestReadNotebook:
    async def _three_cells(self, manager: FakeKernels) -> list[str]:
        ids = [
            await manager.edit_cell("a", "x = 1"),
            await manager.edit_cell("a", "# Notes", cell_type="markdown"),
            await manager.edit_cell("a", "x"),
        ]
        await manager.run_cell("a", ids[2])
        return ids

    async def test_reads_one_cell_by_default(
        self, tools: dict[str, Any], manager: FakeKernels
    ) -> None:
        first, _, _ = await self._three_cells(manager)
        assert await _call(tools, "read_notebook", notebook="a") == (
            f"Cell 0 `{first}` (python, not run):\nx = 1\n\n"
            "(cells 0-0 of 3; pass offset to read more)"
        )

    async def test_offset_and_limit_select_cells(
        self, tools: dict[str, Any], manager: FakeKernels
    ) -> None:
        _, notes, last = await self._three_cells(manager)
        assert await _call(tools, "read_notebook", notebook="a", offset=1, limit=5) == (
            f"Cell 1 `{notes}` (markdown):\n# Notes\n\n"
            f"Cell 2 `{last}` (python, ran [1]):\nx\n\nOutputs:\nran x\n"
        )

    async def test_reading_past_the_end(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        await self._three_cells(manager)
        assert await _call(tools, "read_notebook", notebook="a", offset=3) == (
            "a.ipynb has 3 cells: pass an offset from 0 to 2."
        )

    async def test_cells_read_count_as_read(
        self, tools: dict[str, Any], manager: FakeKernels
    ) -> None:
        first, _, _ = await self._three_cells(manager)
        await _call(tools, "read_notebook", notebook="a")
        assert await _call(
            tools, "edit_notebook_cell", notebook="a", cell_id=first, source="x = 2"
        ) == (f"Cell `{first}` saved in a.ipynb.")


class TestCellTypes:
    async def test_new_cells_are_python_or_markdown(
        self, tools: dict[str, Any], manager: FakeKernels
    ) -> None:
        await _call(tools, "edit_notebook_cell", notebook="a", source="1")
        await _call(tools, "edit_notebook_cell", notebook="a", source="# T", cell_type="markdown")
        await _call(tools, "edit_notebook_cell", notebook="a", source="2", cell_type="python")
        cells = (await manager.read_notebook("a")).cells
        assert [c.cell_type for c in cells] == ["code", "markdown", "code"]

    async def test_editing_a_cell_does_not_change_its_type(
        self, tools: dict[str, Any], manager: FakeKernels
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="1")).split("`")[1]
        assert await _call(
            tools,
            "edit_notebook_cell",
            notebook="a",
            cell_id=cell_id,
            source="# 1",
            cell_type="markdown",
        ) == (
            "edit_notebook_cell changes a cell's source only: change its type with "
            "modify_notebook_cell_type."
        )
        [cell] = (await manager.read_notebook("a")).cells
        assert (cell.cell_type, cell.source) == ("code", "1")

    async def test_modify_a_cells_type(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="# T")).split("`")[
            1
        ]
        assert await _call(
            tools, "modify_notebook_cell_type", notebook="a", cell_id=cell_id, cell_type="markdown"
        ) == (f"Cell `{cell_id}` of a.ipynb is now a markdown cell.")
        assert await _call(
            tools, "modify_notebook_cell_type", notebook="a", cell_id=cell_id, cell_type="markdown"
        ) == (f"Cell `{cell_id}` of a.ipynb is already a markdown cell.")
        [cell] = (await manager.read_notebook("a")).cells
        assert (cell.id, cell.cell_type, cell.source) == (cell_id, "markdown", "# T")


class TestChangesMadeElsewhere:
    @pytest.mark.parametrize(("tool", "args"), _ACTIONS_ON_A_CELL)
    async def test_a_cell_must_be_read_first(
        self, tools: dict[str, Any], manager: FakeKernels, tool: str, args: dict[str, Any]
    ) -> None:
        cell_id = await manager.edit_cell("a", "1")  # written by someone else
        assert await _call(tools, tool, notebook="a", cell_id=cell_id, **args) == (
            f"Read cell `{cell_id}` of a.ipynb (read_notebook_cell or read_notebook) before "
            "changing or running it."
        )
        await _call(tools, "read_notebook_cell", notebook="a", cell_id=cell_id)
        assert "Read" not in await _call(tools, tool, notebook="a", cell_id=cell_id, **args)

    @pytest.mark.parametrize(("tool", "args"), _ACTIONS_ON_A_CELL)
    async def test_a_cell_changed_since_it_was_read_is_left_alone(
        self, tools: dict[str, Any], manager: FakeKernels, tool: str, args: dict[str, Any]
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="1")).split("`")[1]
        await manager.edit_cell("a", "the user's change", cell_id=cell_id)
        assert await _call(tools, tool, notebook="a", cell_id=cell_id, **args) == (
            f"Cell `{cell_id}` of a.ipynb has changed since you last read it: the user or "
            "another agent may be editing the notebook. Read it again (read_notebook_cell or "
            "read_notebook) before changing or running it."
        )
        [cell] = (await manager.read_notebook("a")).cells
        assert cell.source == "the user's change"
        assert "a.ipynb" not in manager.kernels


class TestRunning:
    async def test_a_cell_whose_code_fails_is_an_error(
        self, tools: dict[str, Any], manager: FakeKernels, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="1/0")).split("`")[
            1
        ]
        error = {"output_type": "error", "ename": "E", "evalue": "boom", "traceback": ["E: boom"]}
        failed = MagicMock(outputs=[error], execution_count=1)
        monkeypatch.setattr(manager, "run_cell", AsyncMock(return_value=failed))
        args = {"notebook": "a", "cell_id": cell_id, "summary": "s"}
        call = {"name": "execute_notebook_cell", "args": args, "id": "1", "type": "tool_call"}
        result = await tools["execute_notebook_cell"].ainvoke(call)
        assert result.status == "error"
        assert "boom" in result.content

    async def test_runs_in_the_foreground(
        self, tools: dict[str, Any], manager: FakeKernels
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="x = 1")).split(
            "`"
        )[1]
        assert await _call(tools, "execute_notebook_cell", notebook="a", cell_id=cell_id) == (
            f"Cell `{cell_id}` ran [1]:\nran x = 1\n"
        )
        assert await _call(tools, "read_notebook_cell", notebook="a", cell_id=cell_id) == (
            f"Cell `{cell_id}` (python, ran [1]):\nx = 1\n\nOutputs:\nran x = 1\n"
        )

    async def test_runs_only_once_approved_when_asked(
        self, tools: dict[str, Any], manager: FakeKernels, approval: AsyncMock
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="rm()")).split(
            "`"
        )[1]
        approval.ask_for_command_approval.return_value = False
        declined = await _call(
            tools, "execute_notebook_cell", notebook="a", cell_id=cell_id, request_approval=True
        )
        assert declined.startswith("The user declined to run this cell.")
        approval.ask_for_command_approval.assert_awaited_once_with("rm()")
        assert "a.ipynb" not in manager.kernels

    async def test_runs_in_the_background(
        self, tools: dict[str, Any], manager: FakeKernels, tasks: AsyncMock
    ) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="fit()")).split(
            "`"
        )[1]
        scheduled = await _call(
            tools,
            "execute_notebook_cell",
            notebook="a",
            cell_id=cell_id,
            run_mode=RunMode.BACKGROUND,
        )
        assert scheduled.startswith("Scheduled background task_id=t-1")
        [work] = tasks.submit_task.await_args.args
        assert await work("t-1") == f"Cell `{cell_id}` ran [1]:\nran fit()\n"

    async def test_restart(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="1")).split("`")[1]
        await _call(tools, "execute_notebook_cell", notebook="a", cell_id=cell_id)
        assert await _call(tools, "restart_notebook_kernel", notebook="a") == (
            "Restarted the kernel of a.ipynb: its variables are gone."
        )
        assert manager.kernels["a.ipynb"].restarts == 1

    async def test_interrupt(self, tools: dict[str, Any], manager: FakeKernels) -> None:
        assert await _call(tools, "interrupt_notebook_kernel", notebook="a") == (
            "No cell is running in a.ipynb."
        )
        cell_id = (await _call(tools, "edit_notebook_cell", notebook="a", source="1")).split("`")[1]
        await _call(tools, "execute_notebook_cell", notebook="a", cell_id=cell_id)
        manager.kernels["a.ipynb"].running = True
        assert await _call(tools, "interrupt_notebook_kernel", notebook="a") == (
            "Interrupted the running cell of a.ipynb: it stops with a KeyboardInterrupt, "
            "its outputs are saved and the kernel keeps its variables."
        )
        assert manager.kernels["a.ipynb"].interrupts == 1
