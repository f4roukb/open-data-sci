"""Tools for the notebooks of the user's SageMaker Unified Studio project: list them,
move them to and from the workspace, and run them there."""

import asyncio
import logging
from pathlib import PurePosixPath
from typing import Annotated, Any, ClassVar, override
from uuid import UUID

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.remote_notebooks.base import (
    BaseRemoteNotebookManager,
    CellRecord,
    RemoteNotebookError,
    RemoteRun,
    RemoteRunStatus,
)
from opendatasci.tasks.base import BaseBackgroundTaskManager
from opendatasci.tools.base import OpenDataSciBaseTool
from opendatasci.workspace.base import NOTEBOOKS_PATH, BaseWorkspace, WorkspaceConflictError

logger = logging.getLogger(__name__)

_POLL_SECONDS = 15.0
# Failed checks in a row before giving up on a run: 10 minutes offline, say.
_MAX_FAILED_CHECKS = 40
_MAX_RESULT_CHARS = 30_000
_MAX_LISTED = 50

_SAY_ARGS = """\
    summary:         3-4 word status label (e.g. "Training on SageMaker").
    communication:   Optional update to the user that follows on from your previous ones:
                     what you've found and what you're doing next. The user sees only
                     these updates and your final answer, so keep them informed as you go,
                     but leave it out when there's nothing new to say."""


def _format_cell(cell: CellRecord) -> str:
    parts = [f"Code cell {cell.cell}:", cell.text.strip(), cell.error or ""]
    return "\n".join(filter(None, parts)) if cell.text.strip() or cell.error else ""


def _format_run(run: RemoteRun) -> str:
    cells = "\n\n".join(filter(None, map(_format_cell, run.cells)))
    if len(cells) > _MAX_RESULT_CHARS:
        cells = f"... (start left out)\n{cells[-_MAX_RESULT_CHARS:]}"
    head = f"Run {run.run_id}: {run.status}, {len(run.cells)} code cells done."
    error = f"Error: {run.error}" if run.error else ""
    return "\n\n".join(filter(None, [head, error, cells]))


async def _read_notebook(workspace: BaseWorkspace, path: str) -> bytes:
    """The workspace's notebook at *path*; ``ValueError`` with what to tell the model."""
    if not path.endswith(".ipynb"):
        raise ValueError(f"{path} is not a notebook: give an .ipynb file.")
    try:
        return (await workspace.read_file(path)).content
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc


class ListRemoteNotebooksTool(OpenDataSciBaseTool):
    """List the notebooks of the user's SageMaker project."""

    class CallArgs(BaseModel):
        summary: str
        name_contains: str = ""
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "list_remote_notebooks"
    name: str = TOOL_NAME
    description: str = f"""\
List the notebooks in the user's Amazon SageMaker Unified Studio project, the last
changed first, with the IDs `download_remote_notebook` takes.

These are the project's own, shared with the user's team; `list_notebooks` lists the
workspace's.

Args:
    name_contains:   Only those whose name contains this, whatever the case.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseRemoteNotebookManager

    @override
    async def _arun(self, name_contains: str = "", **kwargs: Any) -> str:
        try:
            notebooks = await self.manager.list_notebooks()
        except RemoteNotebookError as exc:
            return f"Could not list the notebooks: {exc}"
        found = [n for n in notebooks if name_contains.lower() in n.name.lower()]
        if not found:
            return "No notebooks found."
        lines = [
            f"- {n.name} (ID {n.notebook_id}"
            + (f", changed {n.updated_at:%Y-%m-%d %H:%M})" if n.updated_at else ")")
            for n in found[:_MAX_LISTED]
        ]
        if len(found) > _MAX_LISTED:
            lines.append(f"{len(found) - _MAX_LISTED} more: narrow it with name_contains.")
        return "\n".join(lines)


class DownloadRemoteNotebookTool(OpenDataSciBaseTool):
    """Copy a notebook of the user's SageMaker project into the workspace."""

    class CallArgs(BaseModel):
        notebook_id: str
        path: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "download_remote_notebook"
    name: str = TOOL_NAME
    description: str = f"""\
Copy a notebook from the user's Amazon SageMaker Unified Studio project into the
workspace, to read it, change it or run it here. The project's own stays as it is.

Others may have written it: read its code before you run any of it.

Args:
    notebook_id:     Its ID, from `list_remote_notebooks`.
    path:            The new .ipynb file, relative to the workspace. In
                     {NOTEBOOKS_PATH}/, the notebook tools can work on it.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseRemoteNotebookManager
    workspace: BaseWorkspace

    @override
    async def _arun(self, notebook_id: str, path: str, **kwargs: Any) -> str:
        if not path.endswith(".ipynb"):
            return f"{path} is not a notebook: give an .ipynb file."
        try:
            content = await self.manager.download_notebook(notebook_id)
            await self.workspace.write_file(path, content, expected_version=None)
        except RemoteNotebookError as exc:
            return f"Could not download the notebook: {exc}"
        except WorkspaceConflictError:
            return f"{path} already exists: choose another name."
        except (OSError, ValueError) as exc:
            return f"Could not write {path}: {exc}"
        return f"Downloaded to {path}."


class UploadRemoteNotebookTool(OpenDataSciBaseTool):
    """Copy a workspace notebook into the user's SageMaker project."""

    class CallArgs(BaseModel):
        path: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "upload_remote_notebook"
    name: str = TOOL_NAME
    description: str = f"""\
Copy a notebook from the workspace into the user's Amazon SageMaker Unified Studio
project, with its saved outputs and without running it, e.g. to share it with their
team. The user approves every upload.

It becomes a new notebook, even if the project has one of that name: a notebook that
is already there can't be replaced. To run one there, use `run_remote_notebook` alone,
which uploads it too.

Args:
    path:            The .ipynb file, relative to the workspace.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseRemoteNotebookManager
    workspace: BaseWorkspace
    approval_manager: BaseHumanApprovalManager

    @override
    async def _arun(self, path: str, **kwargs: Any) -> str:
        try:
            notebook = await _read_notebook(self.workspace, path)
        except ValueError as exc:
            return str(exc)
        if not await self.approval_manager.ask_for_approval(
            f"Upload {path} to {self.manager.project}",
            "The agent wants to add this notebook to your project, without running it.",
            heads_up="Everyone in the project can see it, saved outputs included.",
        ):
            return "The user declined, so nothing was uploaded."
        try:
            uploaded = await self.manager.upload_notebook(PurePosixPath(path).stem, notebook)
        except RemoteNotebookError as exc:
            return f"Could not upload the notebook: {exc}"
        return f"Uploaded as '{uploaded.name}' (ID {uploaded.notebook_id})."


class RunRemoteNotebookTool(OpenDataSciBaseTool):
    """Run a workspace notebook in the user's SageMaker project, in the background."""

    class CallArgs(BaseModel):
        path: str
        summary: str
        instance_type: Annotated[
            str | None, Field(pattern=r"^(ml|sc)\.[a-z][0-9]+[a-z]*\.[a-z0-9]+$")
        ] = None
        timeout_minutes: Annotated[int, Field(ge=60, le=1440)] = 60
        communication: str | None = None

    _DECLINED_MESSAGE: ClassVar[str] = (
        "The user declined this run, so nothing was uploaded or started. Ask what they'd "
        "prefer before trying again."
    )

    TOOL_NAME: ClassVar[str] = "run_remote_notebook"
    name: str = TOOL_NAME
    description: str = f"""\
Run a whole notebook from the workspace in the user's Amazon SageMaker Unified
Studio project, on an AWS machine, next to the project's data.

Use it when the user asks to run something in SageMaker, or suggest it when the
data is in their project or the work is too heavy for this environment. Anything
else is quicker and free where you already run code.

The user approves every run: it costs money and can read and change the project's
data. It then runs in the background, on a machine that takes a while to start: this
returns a task ID, and you get the cells' outputs when it ends. `check_task` shows
the outputs so far, and `stop_task` stops the run.

Prepare the notebook so that one run is enough:
- Run it here on a small sample first, to find mistakes for free. Keep what differs
  there (where the data is, how much to use) in variables in one cell, and set them
  for the project just before running it.
- It can't see the workspace's files: read data from the project (its S3 folder,
  catalog tables), and write there anything worth keeping, such as a trained model.
- Only what cells print or end with comes back to you, about 10,000 characters each:
  print metrics as you go, save charts as files.
- Each run adds the notebook to the project as a new one, for the user's team too.
  After a failure, fix the workspace notebook and run it again.

Args:
    path:            The .ipynb file, relative to the workspace.
    instance_type:   The machine (e.g. "sc.m5.xlarge"). Omit for the default one, and
                     give one only when the work needs more memory, CPUs or a GPU.
    timeout_minutes: When AWS stops the run, 60 (default, the least it takes) to 1440.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseRemoteNotebookManager
    workspace: BaseWorkspace
    background_task_manager: BaseBackgroundTaskManager
    approval_manager: BaseHumanApprovalManager

    @override
    async def _arun(
        self,
        path: str,
        summary: str,
        instance_type: str | None = None,
        timeout_minutes: int = 60,
        communication: str | None = None,
        **kwargs: Any,
    ) -> str:
        try:
            notebook = await _read_notebook(self.workspace, path)
        except ValueError as exc:
            return str(exc)

        machine = instance_type or "the default one"
        if not await self.approval_manager.ask_for_approval(
            f"Run {path} in {self.manager.project}\n"
            f"Machine: {machine}\nTime limit: {timeout_minutes} minutes",
            "The agent wants to add this notebook to your project and run it there.",
            heads_up=(
                "AWS charges for the machine while it runs, and the notebook can read and "
                "change whatever the project has access to."
            ),
        ):
            return self._DECLINED_MESSAGE

        try:
            run = await self.manager.start_run(
                PurePosixPath(path).stem,
                notebook,
                instance_type=instance_type,
                timeout_minutes=timeout_minutes,
            )
        except RemoteNotebookError as exc:
            return f"The run could not be started: {exc}"

        async def _work(task_id: UUID) -> str:
            return await self._follow(task_id, run)

        task_id = await self.background_task_manager.submit_task(_work, summary=summary)
        return (
            f"Started run {run.run_id} of notebook {run.notebook_id}, followed by background "
            f"task_id={task_id}. You get its outputs when it ends: carry on with something "
            "else, or end your turn."
        )

    async def _follow(self, task_id: UUID, run: RemoteRun) -> str:
        """Report the run's progress until it ends; stop it if the task is cancelled."""
        failed_checks = 0
        try:
            while not run.status.is_final:
                await asyncio.sleep(_POLL_SECONDS)
                try:
                    latest = await self.manager.get_run(run.run_id)
                except RemoteNotebookError as exc:
                    failed_checks += 1
                    if failed_checks < _MAX_FAILED_CHECKS:
                        logger.warning("Could not check run %s: %s", run.run_id, exc)
                        continue
                    raise RemoteNotebookError(
                        f"Lost track of run {run.run_id}, which may still be going: {exc}. "
                        "Once that's solved, check_remote_notebook_run shows it."
                    ) from exc
                failed_checks = 0
                if latest.status is not run.status:
                    await self.background_task_manager.push_activity(task_id, latest.status)
                for cell in latest.cells[len(run.cells) :]:
                    await self.background_task_manager.push_activity(
                        task_id, _format_cell(cell) or f"Code cell {cell.cell}: done"
                    )
                run = latest
        except asyncio.CancelledError:
            try:
                await self.manager.stop_run(run.run_id)
            except RemoteNotebookError as exc:
                logger.warning("Could not stop run %s: %s", run.run_id, exc)
            raise
        if run.status is not RemoteRunStatus.SUCCEEDED:
            raise RemoteNotebookError(_format_run(run))
        return _format_run(run)


class CheckRemoteNotebookRunTool(OpenDataSciBaseTool):
    """Look up a run whose background task is gone."""

    class CallArgs(BaseModel):
        run_id: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "check_remote_notebook_run"
    name: str = TOOL_NAME
    description: str = f"""\
Show the status and outputs of a run started with `run_remote_notebook`, by its run ID.

For runs whose background task is gone, e.g. started before the app was restarted.
Otherwise wait for the task's result, or use `check_task`.

Args:
    run_id:          The run ID `run_remote_notebook` returned.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseRemoteNotebookManager

    @override
    async def _arun(self, run_id: str, **kwargs: Any) -> str:
        try:
            return _format_run(await self.manager.get_run(run_id))
        except RemoteNotebookError as exc:
            return str(exc)


class StopRemoteNotebookRunTool(OpenDataSciBaseTool):
    """Stop a run whose background task is gone."""

    class CallArgs(BaseModel):
        run_id: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "stop_remote_notebook_run"
    name: str = TOOL_NAME
    description: str = f"""\
Stop a run started with `run_remote_notebook`, by its run ID, so that it stops costing money.

For runs whose background task is gone; otherwise use `stop_task`, which stops the run too.

Args:
    run_id:          The run ID `run_remote_notebook` returned.
{_SAY_ARGS}"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseRemoteNotebookManager

    @override
    async def _arun(self, run_id: str, **kwargs: Any) -> str:
        try:
            await self.manager.stop_run(run_id)
        except RemoteNotebookError as exc:
            return f"Could not stop the run: {exc}"
        return f"Asked AWS to stop run {run_id}. check_remote_notebook_run shows when it has."


def create_remote_notebook_tools(
    manager: BaseRemoteNotebookManager,
    *,
    workspace: BaseWorkspace,
    background_task_manager: BaseBackgroundTaskManager,
    approval_manager: BaseHumanApprovalManager,
) -> list[BaseTool]:
    """Return the tools for *manager*'s notebooks, and to run the workspace's there."""
    return [
        ListRemoteNotebooksTool(manager=manager),
        DownloadRemoteNotebookTool(manager=manager, workspace=workspace),
        UploadRemoteNotebookTool(
            manager=manager, workspace=workspace, approval_manager=approval_manager
        ),
        RunRemoteNotebookTool(
            manager=manager,
            workspace=workspace,
            background_task_manager=background_task_manager,
            approval_manager=approval_manager,
        ),
        CheckRemoteNotebookRunTool(manager=manager),
        StopRemoteNotebookRunTool(manager=manager),
    ]
