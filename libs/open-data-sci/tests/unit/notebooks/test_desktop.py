"""DesktopIPythonNotebookManager: .ipynb files under opendatasci/notebooks/, one kernel each."""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import nbformat
import pytest

from opendatasci.configs import OpenDataSciConfig
from opendatasci.notebooks.base import CellChangedError
from opendatasci.notebooks.desktop import DesktopIPythonNotebookManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseStatefulSandbox, StatefulExecResult


class FakeKernel(BaseStatefulSandbox):
    def __init__(self) -> None:
        self.ran: list[str] = []
        self.restarts = 0
        self.closed = False
        self.release: asyncio.Event | None = None
        # Whether a cell is running, as interrupt() reports it.
        self.running = False
        self.interrupts = 0

    async def execute_python(self, code: str) -> StatefulExecResult:
        if self.release is not None:
            await self.release.wait()
        self.ran.append(code)
        return StatefulExecResult(
            execution_count=len(self.ran),
            outputs=[{"output_type": "stream", "name": "stdout", "text": f"ran {code}\n"}],
        )

    async def interrupt(self) -> bool:
        self.interrupts += 1
        return self.running

    async def restart(self) -> None:
        self.restarts += 1

    async def close(self) -> None:
        self.closed = True


class FakeKernels(DesktopIPythonNotebookManager):
    def __init__(self, workspace: Path) -> None:
        super().__init__(workspace, operating_system=OpenDataSciConfig().operating_system)
        self.kernels: dict[str, FakeKernel] = {}

    async def _new_kernel(self, name: str) -> BaseStatefulSandbox:
        self.kernels[name] = FakeKernel()
        return self.kernels[name]


@pytest.fixture
def manager(tmp_path: Path) -> FakeKernels:
    return FakeKernels(tmp_path)


def _on_disk(tmp_path: Path, name: str) -> Any:
    return nbformat.read(tmp_path / "opendatasci" / "notebooks" / name, as_version=4)


def _change_on_disk(tmp_path: Path, name: str, source: str) -> None:
    """Replace the first cell's source, as the user's editor would."""
    notebook = _on_disk(tmp_path, name)
    notebook.cells[0].source = source
    nbformat.write(notebook, tmp_path / "opendatasci" / "notebooks" / name)


class TestEditing:
    async def test_a_new_cell_creates_a_valid_notebook(
        self, manager: FakeKernels, tmp_path: Path
    ) -> None:
        cell_id = await manager.edit_cell("churn", "import pandas as pd")
        notebook = _on_disk(tmp_path, "churn.ipynb")
        nbformat.validate(notebook)
        assert [(c.id, c.cell_type, c.source) for c in notebook.cells] == [
            (cell_id, "code", "import pandas as pd")
        ]
        assert await manager.list_notebooks() == ["churn.ipynb"]

    async def test_cells_are_appended_or_inserted_after_another(self, manager: FakeKernels) -> None:
        first = await manager.edit_cell("a.ipynb", "1")
        last = await manager.edit_cell("a.ipynb", "3")
        middle = await manager.edit_cell("a.ipynb", "# Two", cell_type="markdown", after=first)
        cells = (await manager.read_notebook("a.ipynb")).cells
        assert [c.id for c in cells] == [first, middle, last]
        assert cells[1].cell_type == "markdown"

    async def test_replacing_a_code_cell_clears_its_outputs(self, manager: FakeKernels) -> None:
        cell_id = await manager.edit_cell("a", "1")
        await manager.run_cell("a", cell_id)
        assert await manager.edit_cell("a", "2", cell_id=cell_id) == cell_id
        [cell] = (await manager.read_notebook("a")).cells
        assert (cell.source, cell.outputs, cell.execution_count) == ("2", [], None)

    async def test_deleting_a_cell(self, manager: FakeKernels) -> None:
        keep = await manager.edit_cell("a", "1")
        drop = await manager.edit_cell("a", "2")
        await manager.delete_cell("a", drop)
        assert [c.id for c in (await manager.read_notebook("a")).cells] == [keep]

    async def test_clearing_one_cells_outputs(self, manager: FakeKernels, tmp_path: Path) -> None:
        a = await manager.edit_cell("a", "1")
        b = await manager.edit_cell("a", "2")
        await manager.run_cell("a", a)
        await manager.run_cell("a", b)
        await manager.clear_outputs("a", a)
        cells = (await manager.read_notebook("a")).cells
        assert [(c.outputs, c.execution_count) for c in cells] == [
            ([], None),
            ([{"output_type": "stream", "name": "stdout", "text": "ran 2\n"}], 2),
        ]
        nbformat.validate(_on_disk(tmp_path, "a.ipynb"))

    async def test_clearing_every_cells_outputs(self, manager: FakeKernels) -> None:
        a = await manager.edit_cell("a", "1")
        await manager.edit_cell("a", "# Notes", cell_type="markdown")
        b = await manager.edit_cell("a", "2")
        await manager.run_cell("a", a)
        await manager.run_cell("a", b)
        await manager.clear_outputs("a")
        cells = (await manager.read_notebook("a")).cells
        assert [c.get("outputs") for c in cells] == [[], None, []]
        assert [c.get("execution_count") for c in cells] == [None, None, None]

    async def test_changing_a_cells_type_keeps_its_id_source_and_metadata(
        self, manager: FakeKernels, tmp_path: Path
    ) -> None:
        cell_id = await manager.edit_cell("a", "x = 1")
        await manager.run_cell("a", cell_id)
        await manager.set_cell_type("a", cell_id, "markdown")
        [cell] = _on_disk(tmp_path, "a.ipynb").cells
        assert (cell.id, cell.cell_type, cell.source) == (cell_id, "markdown", "x = 1")
        assert "outputs" not in cell
        nbformat.validate(_on_disk(tmp_path, "a.ipynb"))
        await manager.set_cell_type("a", cell_id, "code")
        [cell] = _on_disk(tmp_path, "a.ipynb").cells
        assert (cell.id, cell.cell_type, cell.outputs, cell.execution_count) == (
            cell_id,
            "code",
            [],
            None,
        )
        with pytest.raises(KeyError, match="nope"):
            await manager.set_cell_type("a", "nope", "code")

    async def test_markdown_cells_have_no_outputs_to_clear(self, manager: FakeKernels) -> None:
        cell_id = await manager.edit_cell("a", "# Title", cell_type="markdown")
        with pytest.raises(ValueError, match="markdown"):
            await manager.clear_outputs("a", cell_id)

    async def test_moving_a_cell_after_another(self, manager: FakeKernels) -> None:
        a = await manager.edit_cell("a", "1")
        b = await manager.edit_cell("a", "2")
        c = await manager.edit_cell("a", "3")
        await manager.move_cell("a", a, after=c)
        assert [x.id for x in (await manager.read_notebook("a")).cells] == [b, c, a]
        await manager.move_cell("a", c, after=b)
        assert [x.id for x in (await manager.read_notebook("a")).cells] == [b, c, a]

    async def test_moving_a_cell_to_the_top(self, manager: FakeKernels) -> None:
        a = await manager.edit_cell("a", "1")
        b = await manager.edit_cell("a", "2")
        await manager.move_cell("a", b)
        assert [x.id for x in (await manager.read_notebook("a")).cells] == [b, a]

    async def test_a_cell_cannot_move_after_itself(self, manager: FakeKernels) -> None:
        a = await manager.edit_cell("a", "1")
        with pytest.raises(ValueError, match="after itself"):
            await manager.move_cell("a", a, after=a)

    async def test_unknown_cells_and_notebooks_are_reported(self, manager: FakeKernels) -> None:
        with pytest.raises(FileNotFoundError, match="missing.ipynb"):
            await manager.read_notebook("missing")
        await manager.edit_cell("a", "1")
        with pytest.raises(KeyError, match="nope"):
            await manager.delete_cell("a", "nope")
        with pytest.raises(KeyError, match="nope"):
            await manager.edit_cell("a", "2", after="nope")
        cell_id = await manager.edit_cell("a", "3")
        with pytest.raises(KeyError, match="nope"):
            await manager.move_cell("a", "nope")
        with pytest.raises(KeyError, match="nope"):
            await manager.move_cell("a", cell_id, after="nope")
        with pytest.raises(KeyError, match="nope"):
            await manager.clear_outputs("a", "nope")
        assert len((await manager.read_notebook("a")).cells) == 2  # nothing moved or lost

    @pytest.mark.parametrize("name", ["../escape", "sub/dir", "", ".hidden"])
    async def test_names_stay_in_the_notebooks_folder(
        self, manager: FakeKernels, name: str
    ) -> None:
        with pytest.raises(ValueError, match="notebook name"):
            await manager.edit_cell(name, "1")


class TestChangesMadeElsewhere:
    async def test_a_change_saved_while_editing_is_kept(
        self, manager: FakeKernels, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await manager.edit_cell("a", "1")
        load = manager._load
        loads = 0

        async def load_then_the_user_saves(name: str) -> Any:
            nonlocal loads
            loaded = await load(name)
            loads += 1
            if loads == 1:  # between this edit's load and its save
                _change_on_disk(tmp_path, name, "the user's change")
            return loaded

        monkeypatch.setattr(manager, "_load", load_then_the_user_saves)
        added = await manager.edit_cell("a", "2")
        cells = _on_disk(tmp_path, "a.ipynb").cells
        assert [c.source for c in cells] == ["the user's change", "2"]
        assert cells[1].id == added

    async def test_a_cell_changed_since_it_was_seen_is_not_replaced_deleted_or_run(
        self, manager: FakeKernels, tmp_path: Path
    ) -> None:
        cell_id = await manager.edit_cell("a", "1")
        _change_on_disk(tmp_path, "a.ipynb", "the user's change")
        with pytest.raises(CellChangedError):
            await manager.edit_cell("a", "2", cell_id=cell_id, expected_source="1")
        with pytest.raises(CellChangedError):
            await manager.delete_cell("a", cell_id, expected_source="1")
        with pytest.raises(CellChangedError):
            await manager.run_cell("a", cell_id, expected_source="1")
        assert [c.source for c in _on_disk(tmp_path, "a.ipynb").cells] == ["the user's change"]
        assert "a.ipynb" not in manager.kernels

    async def test_a_cell_as_it_was_seen_is_replaced_and_run(self, manager: FakeKernels) -> None:
        cell_id = await manager.edit_cell("a", "1")
        await manager.run_cell("a", cell_id, expected_source="1")
        await manager.edit_cell("a", "2", cell_id=cell_id, expected_source="1")
        await manager.delete_cell("a", cell_id, expected_source="2")
        assert (await manager.read_notebook("a")).cells == []


class TestRunning:
    async def test_outputs_and_count_are_saved_in_the_notebook(
        self, manager: FakeKernels, tmp_path: Path
    ) -> None:
        cell_id = await manager.edit_cell("a", "x = 1")
        cell = await manager.run_cell("a", cell_id)
        assert cell.execution_count == 1
        assert cell.outputs == [{"output_type": "stream", "name": "stdout", "text": "ran x = 1\n"}]
        nbformat.validate(_on_disk(tmp_path, "a.ipynb"))
        assert _on_disk(tmp_path, "a.ipynb").cells[0].execution_count == 1

    async def test_each_notebook_has_its_own_kernel(self, manager: FakeKernels) -> None:
        a = await manager.edit_cell("a", "1")
        b = await manager.edit_cell("b", "2")
        await manager.run_cell("a", a)
        await manager.run_cell("b", b)
        await manager.run_cell("a", a)
        assert manager.kernels["a.ipynb"].ran == ["1", "1"]
        assert manager.kernels["b.ipynb"].ran == ["2"]

    async def test_markdown_cells_do_not_run(self, manager: FakeKernels) -> None:
        cell_id = await manager.edit_cell("a", "# Title", cell_type="markdown")
        with pytest.raises(ValueError, match="markdown"):
            await manager.run_cell("a", cell_id)

    async def test_edits_made_while_a_cell_runs_are_kept(self, manager: FakeKernels) -> None:
        slow = await manager.edit_cell("a", "slow")
        await manager.run_cell("a", slow)  # starts the kernel
        manager.kernels["a.ipynb"].release = release = asyncio.Event()
        running = asyncio.create_task(manager.run_cell("a", slow))
        await asyncio.sleep(0)
        added = await manager.edit_cell("a", "added meanwhile")
        release.set()
        await running
        cells = (await manager.read_notebook("a")).cells
        assert [c.id for c in cells] == [slow, added]
        assert cells[0].execution_count == 2

    async def test_interrupt(self, manager: FakeKernels) -> None:
        assert not await manager.interrupt_kernel("a")  # no kernel yet
        await manager.run_cell("a", await manager.edit_cell("a", "1"))
        kernel = manager.kernels["a.ipynb"]
        assert not await manager.interrupt_kernel("a")
        kernel.running = True
        assert await manager.interrupt_kernel("a")
        assert kernel.interrupts == 2

    async def test_restart_and_close(self, manager: FakeKernels) -> None:
        cell_id = await manager.edit_cell("a", "1")
        await manager.run_cell("a", cell_id)
        kernel = manager.kernels["a.ipynb"]
        await manager.restart_kernel("a")
        assert kernel.restarts == 1
        async with manager:
            pass
        assert kernel.closed


async def test_the_desktop_kernels_run_in_the_workspace(tmp_path: Path) -> None:
    manager = DesktopIPythonNotebookManager(
        tmp_path, timeout=9, operating_system=OpenDataSciConfig().operating_system
    )
    kernel = await manager._new_kernel("a.ipynb")
    assert kernel._policy.workspace_path == tmp_path  # type: ignore[attr-defined]
    assert kernel._timeout == 9  # type: ignore[attr-defined]
    kernel._policy.remove()  # type: ignore[attr-defined]


async def test_the_kernels_use_the_agents_environment(tmp_path: Path) -> None:
    env = MagicMock(spec=BasePythonEnv)
    env.is_ready = AsyncMock(return_value=True)
    env.python_executable = tmp_path / "bin" / "python"
    kernel = await DesktopIPythonNotebookManager(
        tmp_path, python_env=env, operating_system=OpenDataSciConfig().operating_system
    )._new_kernel("a.ipynb")
    assert kernel._policy.python_executable == env.python_executable  # type: ignore[attr-defined]
    kernel._policy.remove()  # type: ignore[attr-defined]


@pytest.mark.parametrize(("kwargs", "expected"), [({}, True), ({"gpu_access": False}, False)])
async def test_the_kernels_get_the_gpu_unless_told_not_to(
    tmp_path: Path, kwargs: dict[str, bool], expected: bool
) -> None:
    kernel = await DesktopIPythonNotebookManager(
        tmp_path, operating_system=OpenDataSciConfig().operating_system, **kwargs
    )._new_kernel("a.ipynb")
    assert kernel._policy.gpu_access is expected  # type: ignore[attr-defined]
    kernel._policy.remove()  # type: ignore[attr-defined]
