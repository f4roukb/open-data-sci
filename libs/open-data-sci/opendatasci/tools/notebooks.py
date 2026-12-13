"""Notebook tools: write, search and run the cells of the agent's notebooks."""

import re
from typing import Any, ClassVar, override
from uuid import UUID

from langchain_core.tools import BaseTool
from nbformat import NotebookNode
from pydantic import BaseModel

from opendatasci.human_inputs.human_approval import HumanApprovalBaseManager
from opendatasci.notebooks.base import BaseIPythonNotebookManager, CellType, notebook_name
from opendatasci.tasks.base import BackgroundTaskManagerBase, RunMode
from opendatasci.tools.base import OpenDataSciBaseTool

_GREP_MAX_MATCHES = 200
_OUTLINE_WIDTH = 80

_SAY_ARGS = """\
    summary:       3-4 word status label (e.g. "Adding a cell").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say."""


def format_outputs(outputs: list[dict[str, Any]]) -> str:
    """A cell's nbformat outputs as text for the agent."""
    parts: list[str] = []
    for output in outputs:
        kind = output["output_type"]
        if kind == "stream":
            parts.append(output["text"].removesuffix("\n"))
        elif kind == "error":
            parts.append("\n".join(output["traceback"]) or f"{output['ename']}: {output['evalue']}")
        else:  # execute_result, display_data
            data = output["data"]
            images = [mime for mime in data if mime.startswith("image/")]
            if images:
                parts.append(f"[{images[0]} figure, saved in the notebook]")
            elif "text/plain" in data:
                parts.append(data["text/plain"])
    text = "\n".join(parts)
    if outputs and outputs[-1]["output_type"] == "stream" and outputs[-1]["text"].endswith("\n"):
        text += "\n"
    return text or "(no output)"


def _ran(cell: NotebookNode) -> str:
    return "not run" if cell.execution_count is None else f"ran [{cell.execution_count}]"


def _outline(name: str, notebook: NotebookNode) -> str:
    lines = [name]
    for cell in notebook.cells:
        first = cell.source.split("\n", 1)[0][:_OUTLINE_WIDTH]
        lines.append(f"  `{cell.id}` {cell.cell_type}: {first}")
    return "\n".join(lines)


class _NotebookTool(OpenDataSciBaseTool):
    manager: BaseIPythonNotebookManager

    @override
    async def _arun(self, **kwargs: Any) -> str:
        try:
            return await self._act(**kwargs)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            return str(exc.args[0])

    async def _act(self, *args: Any, **kwargs: Any) -> str:
        raise NotImplementedError


class ListNotebooksTool(_NotebookTool):
    """List the notebooks and their cells."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "list_notebooks"
    name: str = TOOL_NAME
    description: str = f"""\
List your notebooks, each with its cells: id, type and first line.

Args:
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(self, **kwargs: Any) -> str:
        names = await self.manager.list_notebooks()
        outlines = [_outline(name, await self.manager.read_notebook(name)) for name in names]
        return "\n".join(outlines) or "No notebooks yet."


class GrepNotebookTool(_NotebookTool):
    """Search a notebook's cells for a regular expression."""

    class CallArgs(BaseModel):
        notebook: str
        pattern: str
        summary: str
        communication: str | None = None
        ignore_case: bool = False

    TOOL_NAME: ClassVar[str] = "grep_notebook"
    name: str = TOOL_NAME
    description: str = f"""\
Search the source of a notebook's cells for a regular expression.

Returns matching lines as ``\\`cell id\\` line N: text``, at most \
{_GREP_MAX_MATCHES}.

Args:
    notebook:      Notebook name (e.g. "churn").
    pattern:       Python regular expression (e.g. "read_csv", "def \\w+").
    ignore_case:   Match case-insensitively. Defaults to false.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(
        self, notebook: str, pattern: str, ignore_case: bool = False, **kwargs: Any
    ) -> str:
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as exc:
            return f"Invalid pattern: {exc}"
        matches = [
            f"`{cell.id}` line {number}: {line}"
            for cell in (await self.manager.read_notebook(notebook)).cells
            for number, line in enumerate(cell.source.split("\n"), start=1)
            if regex.search(line)
        ]
        if len(matches) > _GREP_MAX_MATCHES:
            matches = [*matches[:_GREP_MAX_MATCHES], "(more matches: narrow the pattern)"]
        return "\n".join(matches) or "No match."


class ReadCellTool(_NotebookTool):
    """Read a cell's source and its outputs."""

    class CallArgs(BaseModel):
        notebook: str
        cell_id: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "read_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Read a cell's source and, for a code cell that ran, its outputs.

Args:
    notebook:      Notebook name (e.g. "churn").
    cell_id:       The cell's id, from list_notebooks or grep_notebook.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(self, notebook: str, cell_id: str, **kwargs: Any) -> str:
        cell = await self.manager.read_cell(notebook, cell_id)
        if cell.cell_type != "code":
            return f"Cell `{cell.id}` ({cell.cell_type}):\n{cell.source}"
        text = f"Cell `{cell.id}` (code, {_ran(cell)}):\n{cell.source}"
        if cell.outputs:
            text += f"\n\nOutputs:\n{format_outputs(cell.outputs)}"
        return text


class EditCellTool(_NotebookTool):
    """Add a cell, or replace one's source."""

    class CallArgs(BaseModel):
        notebook: str
        source: str
        summary: str
        communication: str | None = None
        cell_id: str | None = None
        after: str | None = None
        cell_type: CellType = "code"

    TOOL_NAME: ClassVar[str] = "edit_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Add a cell to a notebook, creating the notebook if needed, or replace a cell's
source. Replacing a code cell clears its outputs; run it again with run_cell.

Args:
    notebook:      Notebook name (e.g. "churn"), a plain file name.
    source:        The cell's full source.
    cell_id:       The cell to replace. Omit to add a new cell.
    after:         Add the new cell after this cell. Omit to add it at the end.
    cell_type:     "code" (default) or "markdown", for a new cell.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(
        self,
        notebook: str,
        source: str,
        cell_id: str | None = None,
        after: str | None = None,
        cell_type: CellType = "code",
        **kwargs: Any,
    ) -> str:
        cell_id = await self.manager.edit_cell(
            notebook, source, cell_id=cell_id, cell_type=cell_type, after=after
        )
        return f"Cell `{cell_id}` saved in {notebook_name(notebook)}."


class DeleteCellTool(_NotebookTool):
    """Delete a cell."""

    class CallArgs(BaseModel):
        notebook: str
        cell_id: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "delete_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Delete a cell from a notebook. Variables it defined stay in the kernel until
it restarts.

Args:
    notebook:      Notebook name (e.g. "churn").
    cell_id:       The cell to delete.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(self, notebook: str, cell_id: str, **kwargs: Any) -> str:
        await self.manager.delete_cell(notebook, cell_id)
        return f"Cell `{cell_id}` deleted from {notebook_name(notebook)}."


class MoveCellTool(_NotebookTool):
    """Move a cell."""

    class CallArgs(BaseModel):
        notebook: str
        cell_to_move_id: str
        summary: str
        communication: str | None = None
        after_cell_id: str | None = None

    TOOL_NAME: ClassVar[str] = "move_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Move a cell within a notebook. Its source and outputs move with it.

Args:
    notebook:        Notebook name (e.g. "churn").
    cell_to_move_id: The cell to move.
    after_cell_id:   Put it after this cell. Omit to put it at the top.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(
        self,
        notebook: str,
        cell_to_move_id: str,
        after_cell_id: str | None = None,
        **kwargs: Any,
    ) -> str:
        await self.manager.move_cell(notebook, cell_to_move_id, after=after_cell_id)
        where = (
            f"to the top of {notebook_name(notebook)}"
            if after_cell_id is None
            else f"after cell `{after_cell_id}` in {notebook_name(notebook)}"
        )
        return f"Moved cell `{cell_to_move_id}` {where}."


class ClearCellOutputTool(_NotebookTool):
    """Clear a code cell's outputs, or every cell's."""

    class CallArgs(BaseModel):
        notebook: str
        summary: str
        communication: str | None = None
        cell_id: str | None = None

    TOOL_NAME: ClassVar[str] = "clear_cell_output"
    name: str = TOOL_NAME
    description: str = f"""\
Clear a code cell's outputs and execution count, or those of every cell. The
kernel keeps its variables.

Args:
    notebook:      Notebook name (e.g. "churn").
    cell_id:       The code cell to clear. Omit to clear every cell.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(self, notebook: str, cell_id: str | None = None, **kwargs: Any) -> str:
        await self.manager.clear_outputs(notebook, cell_id)
        which = "every cell" if cell_id is None else f"cell `{cell_id}`"
        return f"Cleared the outputs of {which} in {notebook_name(notebook)}."


class RunCellTool(_NotebookTool):
    """Run a code cell in its notebook's kernel."""

    class CallArgs(BaseModel):
        notebook: str
        cell_id: str
        summary: str
        communication: str | None = None
        run_mode: RunMode = RunMode.FOREGROUND
        request_approval: bool = False

    _DECLINED_MESSAGE: ClassVar[str] = (
        "The user declined to run this cell. If it had a potential security risk, maybe "
        "you need to try a safer approach that the user may be more inclined to accept. "
        "Never attempt to run harmful code."
    )

    TOOL_NAME: ClassVar[str] = "run_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Run a code cell in its notebook's kernel, which keeps the variables of the cells
run before it, like Jupyter. Its outputs are saved in the notebook and returned.

Cells run in the workspace directory, with its Python environment and no network;
``.opendatasci/`` is read-only. A cell that runs too long is interrupted and the
kernel keeps its variables.

# Background runs
Set ``run_mode="background"`` for long cells you don't need right away
(training): it returns a task ID immediately; `check_task`/`list_tasks` inspect
the run and `stop_task` interrupts it. Cells of the same notebook run one at a time.

Args:
    notebook:         Notebook name (e.g. "churn").
    cell_id:          The code cell to run.
    run_mode:         "foreground" (default) waits for the outputs; "background"
                      returns a task ID immediately.
    request_approval: True when the cell could disrupt the user's device or
                      active work in any way: it then runs only once the user
                      approves. Leave False for trivially safe read-only work.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    background_task_manager: BackgroundTaskManagerBase
    approval_manager: HumanApprovalBaseManager

    @override
    async def _act(
        self,
        notebook: str,
        cell_id: str,
        summary: str,
        run_mode: RunMode = RunMode.FOREGROUND,
        request_approval: bool = False,
        **kwargs: Any,
    ) -> str:
        if request_approval:
            cell = await self.manager.read_cell(notebook, cell_id)
            if not await self.approval_manager.ask_for_command_approval(cell.source):
                return self._DECLINED_MESSAGE

        if run_mode == RunMode.FOREGROUND:
            return await self._run(notebook, cell_id)

        async def _work(task_id: UUID) -> str:
            return await self._run(notebook, cell_id)

        task_id = await self.background_task_manager.submit_task(_work, summary=summary)
        return (
            f"Scheduled background task_id={task_id} — {summary}\n"
            "Use `check_task`/`list_tasks` to monitor and `stop_task` to stop it; "
            "read_cell shows its outputs once it has run."
        )

    async def _run(self, notebook: str, cell_id: str) -> str:
        cell = await self.manager.run_cell(notebook, cell_id)
        ran = "" if cell.execution_count is None else f" [{cell.execution_count}]"
        return f"Cell `{cell_id}` ran{ran}:\n{format_outputs(cell.outputs)}"


class RestartKernelTool(_NotebookTool):
    """Restart a notebook's kernel."""

    class CallArgs(BaseModel):
        notebook: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "restart_kernel"
    name: str = TOOL_NAME
    description: str = f"""\
Restart a notebook's kernel, clearing all its variables, e.g. to check the
notebook runs from the top or to free memory.

Args:
    notebook:      Notebook name (e.g. "churn").
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(self, notebook: str, **kwargs: Any) -> str:
        await self.manager.restart_kernel(notebook)
        return f"Restarted the kernel of {notebook_name(notebook)}: its variables are gone."


NOTEBOOK_TOOL_NAMES = frozenset(
    tool.TOOL_NAME
    for tool in (
        ListNotebooksTool,
        GrepNotebookTool,
        ReadCellTool,
        EditCellTool,
        DeleteCellTool,
        MoveCellTool,
        ClearCellOutputTool,
        RunCellTool,
        RestartKernelTool,
    )
)


def create_notebook_tools(
    manager: BaseIPythonNotebookManager,
    *,
    background_task_manager: BackgroundTaskManagerBase,
    approval_manager: HumanApprovalBaseManager,
) -> list[BaseTool]:
    """Return the tools that write, search and run *manager*'s notebooks."""
    return [
        ListNotebooksTool(manager=manager),
        GrepNotebookTool(manager=manager),
        ReadCellTool(manager=manager),
        EditCellTool(manager=manager),
        DeleteCellTool(manager=manager),
        MoveCellTool(manager=manager),
        ClearCellOutputTool(manager=manager),
        RunCellTool(
            manager=manager,
            background_task_manager=background_task_manager,
            approval_manager=approval_manager,
        ),
        RestartKernelTool(manager=manager),
    ]
