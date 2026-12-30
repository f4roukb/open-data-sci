"""Notebook tools: write, search and run the cells of the agent's notebooks.

The user or other agents may change a notebook at the same time. An agent may
replace, delete or run a cell only as it last read or wrote it: its tools
remember the source of every cell they read or wrote, and the manager refuses
(:class:`~opendatasci.notebooks.base.CellChangedError`) when the cell no longer
has it.
"""

import re
from typing import Any, ClassVar, Literal, override
from uuid import UUID

from langchain_core.tools import BaseTool, ToolException
from nbformat import NotebookNode
from pydantic import BaseModel

from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.notebooks.base import (
    BaseNotebookManager,
    CellChangedError,
    NotebookChangedError,
    notebook_name,
)
from opendatasci.tasks.base import BaseBackgroundTaskManager, RunMode
from opendatasci.tools.base import OpenDataSciBaseTool

_GREP_MAX_MATCHES = 200
_OUTLINE_WIDTH = 80

# The cell types as the agent knows them: code cells run Python.
AgentCellType = Literal["python", "markdown"]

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


def _type(cell: NotebookNode) -> str:
    return "python" if cell.cell_type == "code" else str(cell.cell_type)


def _format_cell(label: str, cell: NotebookNode) -> str:
    if cell.cell_type != "code":
        return f"{label} ({_type(cell)}):\n{cell.source}"
    text = f"{label} (python, {_ran(cell)}):\n{cell.source}"
    if cell.outputs:
        text += f"\n\nOutputs:\n{format_outputs(cell.outputs)}"
    return text


def _outline(name: str, notebook: NotebookNode) -> str:
    lines = [name]
    for cell in notebook.cells:
        first = cell.source.split("\n", 1)[0][:_OUTLINE_WIDTH]
        lines.append(f"  `{cell.id}` {_type(cell)}: {first}")
    return "\n".join(lines)


class _SeenSources:
    """The source of each cell as one agent last read or wrote it."""

    def __init__(self) -> None:
        self._by_cell: dict[tuple[str, str], str] = {}

    def get(self, notebook: str, cell_id: str) -> str | None:
        return self._by_cell.get((notebook_name(notebook), cell_id))

    def set(self, notebook: str, cell_id: str, source: str) -> None:
        self._by_cell[(notebook_name(notebook), cell_id)] = source

    def forget(self, notebook: str, cell_id: str) -> None:
        self._by_cell.pop((notebook_name(notebook), cell_id), None)


def _not_read(notebook: str, cell_id: str) -> str:
    return (
        f"Read cell `{cell_id}` of {notebook_name(notebook)} (read_notebook_cell or "
        "read_notebook) before changing or running it."
    )


def _changed(notebook: str, cell_id: str) -> str:
    return (
        f"Cell `{cell_id}` of {notebook_name(notebook)} has changed since you last read it: "
        "the user or another agent may be editing the notebook. Read it again "
        "(read_notebook_cell or read_notebook) before changing or running it."
    )


class _NotebookTool(OpenDataSciBaseTool):
    manager: BaseNotebookManager

    @override
    async def _arun(self, **kwargs: Any) -> str:
        try:
            return await self._act(**kwargs)
        except CellChangedError:
            return _changed(kwargs["notebook"], kwargs["cell_id"])
        except (FileNotFoundError, KeyError, ValueError, NotebookChangedError) as exc:
            raise ToolException(str(exc.args[0])) from exc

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


class ReadNotebookCellTool(_NotebookTool):
    """Read a cell's source and its outputs."""

    class CallArgs(BaseModel):
        notebook: str
        cell_id: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "read_notebook_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Read a cell's source and, for a code cell that ran, its outputs.

Args:
    notebook:      Notebook name (e.g. "churn").
    cell_id:       The cell's id, from list_notebooks or grep_notebook.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    seen: _SeenSources

    @override
    async def _act(self, notebook: str, cell_id: str, **kwargs: Any) -> str:
        cell = await self.manager.read_cell(notebook, cell_id)
        self.seen.set(notebook, cell_id, cell.source)
        return _format_cell(f"Cell `{cell.id}`", cell)


class ReadNotebookTool(_NotebookTool):
    """Read a notebook's cells in order, a few at a time."""

    class CallArgs(BaseModel):
        notebook: str
        summary: str
        communication: str | None = None
        offset: int = 0
        limit: int = 1

    TOOL_NAME: ClassVar[str] = "read_notebook"
    name: str = TOOL_NAME
    description: str = f"""Read a notebook's cells in order: their sources and, for python cells that ran,
their outputs. Each cell shows its position and id.

Args:
    notebook:      Notebook name (e.g. "churn").
    offset:        Position of the first cell to read, from 0. Defaults to 0.
    limit:         How many cells to read. Defaults to 1.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    seen: _SeenSources

    @override
    async def _act(self, notebook: str, offset: int = 0, limit: int = 1, **kwargs: Any) -> str:
        name = notebook_name(notebook)
        cells = (await self.manager.read_notebook(name)).cells
        if not cells:
            return f"{name} has no cells."
        start = max(offset, 0)
        if start >= len(cells):
            return f"{name} has {len(cells)} cells: pass an offset from 0 to {len(cells) - 1}."
        shown = cells[start : start + max(limit, 1)]
        texts = []
        for position, cell in enumerate(shown, start):
            self.seen.set(name, cell.id, cell.source)
            texts.append(_format_cell(f"Cell {position} `{cell.id}`", cell))
        text = "\n\n".join(texts)
        end = start + len(shown) - 1
        if end < len(cells) - 1:
            text += f"\n\n(cells {start}-{end} of {len(cells)}; pass offset to read more)"
        return text


class EditNotebookCellTool(_NotebookTool):
    """Add a cell, or replace one's source."""

    class CallArgs(BaseModel):
        notebook: str
        source: str
        summary: str
        communication: str | None = None
        cell_id: str | None = None
        after: str | None = None
        cell_type: AgentCellType | None = None

    TOOL_NAME: ClassVar[str] = "edit_notebook_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Add a cell to a notebook, creating the notebook if needed, or replace a cell's
source. Replacing a python cell clears its outputs; run it again with
execute_notebook_cell. To replace a cell, you must have read it (read_notebook or
read_notebook_cell), or written it, since it last changed. To change a cell's
type, use modify_notebook_cell_type.

Args:
    notebook:      Notebook name (e.g. "churn"), a plain file name.
    source:        The cell's full source.
    cell_id:       The cell to replace. Omit to add a new cell.
    after:         Add the new cell after this cell. Omit to add it at the end.
    cell_type:     "python" (default) or "markdown", for a new cell only.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    seen: _SeenSources

    @override
    async def _act(
        self,
        notebook: str,
        source: str,
        cell_id: str | None = None,
        after: str | None = None,
        cell_type: AgentCellType | None = None,
        **kwargs: Any,
    ) -> str:
        if cell_id is not None and cell_type is not None:
            return (
                "edit_notebook_cell changes a cell's source only: change its type with "
                "modify_notebook_cell_type."
            )
        expected = None
        if cell_id is not None:
            expected = self.seen.get(notebook, cell_id)
            if expected is None:
                return _not_read(notebook, cell_id)
        cell_id = await self.manager.edit_cell(
            notebook,
            source,
            cell_id=cell_id,
            expected_source=expected,
            cell_type="markdown" if cell_type == "markdown" else "code",
            after=after,
        )
        self.seen.set(notebook, cell_id, source)
        return f"Cell `{cell_id}` saved in {notebook_name(notebook)}."


class ModifyNotebookCellTypeTool(_NotebookTool):
    """Change a cell's type, keeping its source."""

    class CallArgs(BaseModel):
        notebook: str
        cell_id: str
        cell_type: AgentCellType
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "modify_notebook_cell_type"
    name: str = TOOL_NAME
    description: str = f"""Make a cell a python or a markdown cell, keeping its id and source. A python cell
made markdown loses its outputs.

Args:
    notebook:      Notebook name (e.g. "churn").
    cell_id:       The cell to change.
    cell_type:     "python" or "markdown".
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(
        self, notebook: str, cell_id: str, cell_type: AgentCellType, **kwargs: Any
    ) -> str:
        name = notebook_name(notebook)
        changed = await self.manager.set_cell_type(
            name, cell_id, "markdown" if cell_type == "markdown" else "code"
        )
        return (
            f"Cell `{cell_id}` of {name} is {'now' if changed else 'already'} a {cell_type} cell."
        )


class DeleteNotebookCellTool(_NotebookTool):
    """Delete a cell."""

    class CallArgs(BaseModel):
        notebook: str
        cell_id: str
        summary: str
        communication: str | None = None
        request_approval: bool = True

    _DECLINED_MESSAGE: ClassVar[str] = (
        "The user declined to delete this cell: keep it, or ask the user what they want."
    )

    TOOL_NAME: ClassVar[str] = "delete_notebook_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Delete a cell from a notebook. Variables it defined stay in the kernel until
it restarts. You must have read the cell (read_notebook or read_notebook_cell),
or written it, since it last changed.

Args:
    notebook:         Notebook name (e.g. "churn").
    cell_id:          The cell to delete.
    request_approval: True (default): the cell is deleted only once the user
                      approves. Set False only when the user asked for this
                      deletion or already approved it.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    seen: _SeenSources
    approval_manager: BaseHumanApprovalManager

    @override
    async def _act(
        self, notebook: str, cell_id: str, request_approval: bool = True, **kwargs: Any
    ) -> str:
        name = notebook_name(notebook)
        expected = self.seen.get(name, cell_id)
        if expected is None:
            return _not_read(name, cell_id)
        if request_approval and not await self.approval_manager.ask_for_approval(
            expected,
            f"The agent wants to delete this cell of {name}.",
            heads_up="The cell's source and outputs will be lost.",
        ):
            return self._DECLINED_MESSAGE
        await self.manager.delete_cell(notebook, cell_id, expected_source=expected)
        self.seen.forget(notebook, cell_id)
        return f"Cell `{cell_id}` deleted from {notebook_name(notebook)}."


class MoveNotebookCellTool(_NotebookTool):
    """Move a cell."""

    class CallArgs(BaseModel):
        notebook: str
        cell_to_move_id: str
        summary: str
        communication: str | None = None
        after_cell_id: str | None = None

    TOOL_NAME: ClassVar[str] = "move_notebook_cell"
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


class ClearNotebookOutputsTool(_NotebookTool):
    """Clear a code cell's outputs, or every cell's."""

    class CallArgs(BaseModel):
        notebook: str
        summary: str
        communication: str | None = None
        cell_id: str | None = None

    TOOL_NAME: ClassVar[str] = "clear_notebook_outputs"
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


class ExecuteNotebookCellTool(_NotebookTool):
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

    TOOL_NAME: ClassVar[str] = "execute_notebook_cell"
    name: str = TOOL_NAME
    description: str = f"""\
Run a code cell in its notebook's kernel, which keeps the variables of the cells
run before it, like Jupyter. Its outputs are saved in the notebook and returned.

Cells run in the workspace directory, with its Python environment and no network;
``.opendatasci/`` is read-only. A cell that runs too long is interrupted and the
kernel keeps its variables. You must have read the cell (read_notebook or
read_notebook_cell), or written it, since it last changed.

# Background runs
Set ``run_mode="background"`` for long cells you don't need right away
(training): it returns a task ID immediately; `check_task`/`list_tasks` inspect
the run and `interrupt_notebook_kernel` stops it, keeping its outputs so far. Cells
of the same notebook run one at a time.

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

    seen: _SeenSources
    background_task_manager: BaseBackgroundTaskManager
    approval_manager: BaseHumanApprovalManager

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
        # What the agent saw is what the user approves and what runs.
        source = self.seen.get(notebook, cell_id)
        if source is None:
            return _not_read(notebook, cell_id)
        if request_approval and not await self.approval_manager.ask_for_command_approval(source):
            return self._DECLINED_MESSAGE

        if run_mode == RunMode.FOREGROUND:
            text, failed = await self._run(notebook, cell_id, source)
            if failed:
                raise ToolException(text)
            return text

        async def _work(task_id: UUID) -> str:
            return (await self._run(notebook, cell_id, source))[0]

        task_id = await self.background_task_manager.submit_task(_work, summary=summary)
        return (
            f"Scheduled background task_id={task_id} — {summary}\n"
            "Use `check_task`/`list_tasks` to monitor and `interrupt_notebook_kernel` to "
            "stop it; read_notebook_cell shows its outputs once it has run."
        )

    async def _run(self, notebook: str, cell_id: str, source: str) -> tuple[str, bool]:
        """What to tell the agent once the cell has run, and whether its code failed."""
        try:
            cell = await self.manager.run_cell(notebook, cell_id, expected_source=source)
        except CellChangedError:
            return _changed(notebook, cell_id), False
        ran = "" if cell.execution_count is None else f" [{cell.execution_count}]"
        failed = any(output["output_type"] == "error" for output in cell.outputs)
        return f"Cell `{cell_id}` ran{ran}:\n{format_outputs(cell.outputs)}", failed


class RestartNotebookKernelTool(_NotebookTool):
    """Restart a notebook's kernel."""

    class CallArgs(BaseModel):
        notebook: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "restart_notebook_kernel"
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


class InterruptNotebookKernelTool(_NotebookTool):
    """Interrupt the cell running in a notebook's kernel."""

    class CallArgs(BaseModel):
        notebook: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "interrupt_notebook_kernel"
    name: str = TOOL_NAME
    description: str = f"""\
Interrupt the cell running in a notebook's kernel, as Jupyter's interrupt does,
e.g. a background run that takes too long or went wrong. The cell stops with a
KeyboardInterrupt, its outputs so far are saved, and the kernel keeps its variables.

Args:
    notebook:      Notebook name (e.g. "churn").
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _act(self, notebook: str, **kwargs: Any) -> str:
        name = notebook_name(notebook)
        if not await self.manager.interrupt_kernel(name):
            return f"No cell is running in {name}."
        return (
            f"Interrupted the running cell of {name}: it stops with a KeyboardInterrupt, "
            "its outputs are saved and the kernel keeps its variables."
        )


NOTEBOOK_TOOL_NAMES = frozenset(
    tool.TOOL_NAME
    for tool in (
        ListNotebooksTool,
        GrepNotebookTool,
        ReadNotebookTool,
        ReadNotebookCellTool,
        EditNotebookCellTool,
        ModifyNotebookCellTypeTool,
        DeleteNotebookCellTool,
        MoveNotebookCellTool,
        ClearNotebookOutputsTool,
        ExecuteNotebookCellTool,
        RestartNotebookKernelTool,
        InterruptNotebookKernelTool,
    )
)


def create_notebook_tools(
    manager: BaseNotebookManager,
    *,
    background_task_manager: BaseBackgroundTaskManager,
    approval_manager: BaseHumanApprovalManager,
) -> list[BaseTool]:
    """Return the tools that write, search and run *manager*'s notebooks."""
    seen = _SeenSources()
    return [
        ListNotebooksTool(manager=manager),
        GrepNotebookTool(manager=manager),
        ReadNotebookTool(manager=manager, seen=seen),
        ReadNotebookCellTool(manager=manager, seen=seen),
        EditNotebookCellTool(manager=manager, seen=seen),
        ModifyNotebookCellTypeTool(manager=manager),
        DeleteNotebookCellTool(manager=manager, seen=seen, approval_manager=approval_manager),
        MoveNotebookCellTool(manager=manager),
        ClearNotebookOutputsTool(manager=manager),
        ExecuteNotebookCellTool(
            manager=manager,
            seen=seen,
            background_task_manager=background_task_manager,
            approval_manager=approval_manager,
        ),
        RestartNotebookKernelTool(manager=manager),
        InterruptNotebookKernelTool(manager=manager),
    ]
