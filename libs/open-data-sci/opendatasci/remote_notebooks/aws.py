"""The notebooks of an Amazon SageMaker Unified Studio project (requires the ``aws`` extra).

Unified Studio's notebooks are managed through the Amazon DataZone API, which
runs a whole notebook on a machine of its own. The API doesn't give the cells'
outputs, so the copy that runs starts with a cell (``_recorder.py``) that saves
them to the project's S3 folder:

* ``<project folder>/opendatasci/<key>/notebook.ipynb``: what is imported.
* ``<project folder>/opendatasci/<key>/outputs.json``: what its cells gave so far.

Uploads go through the same kind of folder. Each run or upload imports a new
notebook, as the API can't change a notebook's cells.

The credentials need, on the project: ``datazone:ListEnvironmentBlueprints``,
``ListEnvironments``, ``GetEnvironment``, ``ListNotebooks``, ``GetNotebook``,
``StartNotebookImport``, ``StartNotebookExport``, ``GetNotebookExport``,
``StartNotebookRun``, ``GetNotebookRun`` and ``StopNotebookRun``, and
``s3:GetObject`` and ``s3:PutObject`` on its folder. They stay in this process:
the agent's code never sees them. Notebooks run with the project's own role.
"""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, override
from uuid import uuid4

import boto3
import nbformat
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import TypeAdapter

from opendatasci._utils.aws_utils import aws_call
from opendatasci.remote_notebooks.base import (
    BaseRemoteNotebookManager,
    CellRecord,
    RemoteNotebook,
    RemoteNotebookError,
    RemoteRun,
    RemoteRunStatus,
)

__all__ = ["SageMakerNotebookManager"]

_RECORDER = Path(__file__).parent / "_recorder.py"
_KEY_METADATA = "opendatasci_key"  # on each run: its folder's name, and that it's ours
_TRANSFER_POLL_SECONDS = 2.0
_TRANSFER_TIMEOUT_SECONDS = 120.0
_MAX_LISTED = 500
_RECORDER_CALL = "_opendatasci_record("
_CELLS: TypeAdapter[list[CellRecord]] = TypeAdapter(list[CellRecord])


class SageMakerNotebookManager(BaseRemoteNotebookManager):
    """The notebooks of one SageMaker Unified Studio project.

    Args:
        domain_id: The project's domain, ``dzd...``.
        project_id: The project.
        session: The boto3 session to act with, in the project's region: a
            profile's on the desktop, or the tenant's in a service (see
            :func:`~opendatasci.aws_credentials.assume_role_session`).
    """

    def __init__(self, *, domain_id: str, project_id: str, session: boto3.Session) -> None:
        self._domain_id = domain_id
        self._project_id = project_id
        self._region = session.region_name
        self._datazone = session.client("datazone")
        self._s3 = session.client("s3")
        self._folder: tuple[str, str] | None = None

    @property
    @override
    def project(self) -> str:
        return (
            f"SageMaker Unified Studio project {self._project_id} "
            f"(domain {self._domain_id}, {self._region})"
        )

    @override
    async def list_notebooks(self) -> list[RemoteNotebook]:
        notebooks: list[RemoteNotebook] = []
        page: dict[str, Any] = {}
        while len(notebooks) < _MAX_LISTED:
            response = await self._call(
                self._datazone.list_notebooks,
                domainIdentifier=self._domain_id,
                owningProjectIdentifier=self._project_id,
                sortBy="UPDATED_AT",
                sortOrder="DESCENDING",
                status="ACTIVE",
                **page,
            )
            notebooks += [
                RemoteNotebook(
                    notebook_id=item["id"], name=item["name"], updated_at=item.get("updatedAt")
                )
                for item in response["items"]
            ]
            if not response.get("nextToken"):
                break
            page = {"nextToken": response["nextToken"]}
        return notebooks

    @override
    async def upload_notebook(self, name: str, notebook: bytes) -> RemoteNotebook:
        document = _parse(notebook)
        key = uuid4().hex
        return RemoteNotebook(notebook_id=await self._import(name, document, key), name=name)

    @override
    async def download_notebook(self, notebook_id: str) -> bytes:
        started = await self._call(
            self._datazone.start_notebook_export,
            domainIdentifier=self._domain_id,
            owningProjectIdentifier=self._project_id,
            notebookIdentifier=notebook_id,
            fileFormat="IPYNB",
        )

        async def exported() -> dict[str, Any] | None:
            export: dict[str, Any] = await self._call(
                self._datazone.get_notebook_export,
                domainIdentifier=self._domain_id,
                identifier=started["id"],
            )
            if export["status"] == "FAILED":
                reason = export.get("error", {}).get("message", "no reason given")
                raise RemoteNotebookError(f"The notebook could not be exported: {reason}")
            return export if export["status"] == "SUCCEEDED" else None

        export = await self._wait_for(exported, "export")
        bucket, _, key = export["outputLocation"]["s3"]["uri"].removeprefix("s3://").partition("/")
        response = await self._call(self._s3.get_object, Bucket=bucket, Key=key)
        document = _parse(await self._call(response["Body"].read))
        # A notebook run from here has our recorder, which the workspace's copy doesn't need.
        document.cells = [cell for cell in document.cells if _RECORDER_CALL not in cell.source]
        return _dump(document)

    @override
    async def start_run(
        self, name: str, notebook: bytes, *, instance_type: str | None, timeout_minutes: int
    ) -> RemoteRun:
        document = _parse(notebook)
        key = uuid4().hex
        bucket, folder = await self._run_folder(key)
        _add_recorder(document, bucket, f"{folder}/outputs.json")
        notebook_id = await self._import(name, document, key)
        run = await self._call(
            self._datazone.start_notebook_run,
            domainIdentifier=self._domain_id,
            owningProjectIdentifier=self._project_id,
            notebookIdentifier=notebook_id,
            timeoutConfiguration={"runTimeoutInMinutes": timeout_minutes},
            metadata={_KEY_METADATA: key},
            clientToken=key,
            **({"computeConfiguration": {"instanceType": instance_type}} if instance_type else {}),
        )
        return _to_run(run, [])

    @override
    async def get_run(self, run_id: str) -> RemoteRun:
        run, key = await self._own_run(run_id)
        return _to_run(run, await self._read_cells(key))

    @override
    async def stop_run(self, run_id: str) -> None:
        await self._own_run(run_id)
        await self._call(
            self._datazone.stop_notebook_run, domainIdentifier=self._domain_id, identifier=run_id
        )

    async def _own_run(self, run_id: str) -> tuple[dict[str, Any], str]:
        """The run and its folder's key, if :meth:`start_run` started it in this
        project: the agent has no business with the team's other runs."""
        run = await self._call(
            self._datazone.get_notebook_run, domainIdentifier=self._domain_id, identifier=run_id
        )
        key = (run.get("metadata") or {}).get(_KEY_METADATA, "")
        if run["owningProjectId"] != self._project_id or not re.fullmatch("[0-9a-f]{32}", key):
            raise RemoteNotebookError(f"Run {run_id} was not started by OpenDataSci.")
        return run, key

    async def _import(self, name: str, document: Any, key: str) -> str:
        """Add *document* to the project through the folder *key*; its notebook ID."""
        bucket, folder = await self._run_folder(key)
        file = f"{folder}/notebook.ipynb"
        await self._call(self._s3.put_object, Bucket=bucket, Key=file, Body=_dump(document))
        started = await self._call(
            self._datazone.start_notebook_import,
            domainIdentifier=self._domain_id,
            owningProjectIdentifier=self._project_id,
            name=name,
            sourceLocation={"s3": f"s3://{bucket}/{file}"},
            clientToken=key,
        )

        async def imported() -> str | None:
            notebook = await self._call(
                self._datazone.get_notebook,
                domainIdentifier=self._domain_id,
                identifier=started["notebookId"],
            )
            if notebook["status"] not in ("ACTIVE", "SYNC_IN_PROGRESS"):
                reason = notebook.get("error", {}).get("message", notebook["status"])
                raise RemoteNotebookError(f"The notebook could not be imported: {reason}")
            return started["notebookId"] if notebook["status"] == "ACTIVE" else None

        return await self._wait_for(imported, "import")

    @staticmethod
    async def _wait_for[T](check: Callable[[], Awaitable[T | None]], what: str) -> T:
        try:
            async with asyncio.timeout(_TRANSFER_TIMEOUT_SECONDS):
                while (result := await check()) is None:
                    await asyncio.sleep(_TRANSFER_POLL_SECONDS)
                return result
        except TimeoutError as exc:
            raise RemoteNotebookError(f"The notebook's {what} did not finish in time.") from exc

    async def _read_cells(self, key: str) -> list[CellRecord]:
        bucket, folder = await self._run_folder(key)
        try:
            response = await self._call(
                self._s3.get_object, Bucket=bucket, Key=f"{folder}/outputs.json"
            )
        except RemoteNotebookError as exc:
            cause = exc.__cause__
            if isinstance(cause, ClientError) and cause.response["Error"]["Code"] == "NoSuchKey":
                return []  # no cell ran yet
            raise
        return _CELLS.validate_json(await self._call(response["Body"].read))

    async def _run_folder(self, key: str) -> tuple[str, str]:
        """The bucket and key prefix of a run's folder."""
        if self._folder is None:
            self._folder = await self._project_folder()
        bucket, prefix = self._folder
        return bucket, "/".join(filter(None, [prefix, "opendatasci", key]))

    async def _project_folder(self) -> tuple[str, str]:
        """The project's S3 bucket and prefix: the ``s3BucketPath`` of its tooling
        environment, the first deployed if it has several."""
        for blueprint_name in ("Tooling", "ToolingLite"):
            blueprints = await self._call(
                self._datazone.list_environment_blueprints,
                domainIdentifier=self._domain_id,
                managed=True,
                name=blueprint_name,
            )
            for blueprint in blueprints["items"][:1]:
                environments = await self._call(
                    self._datazone.list_environments,
                    domainIdentifier=self._domain_id,
                    projectIdentifier=self._project_id,
                    environmentBlueprintIdentifier=blueprint["id"],
                )
                if not environments["items"]:
                    continue
                first = min(
                    environments["items"], key=lambda e: e.get("deploymentOrder", float("inf"))
                )
                environment = await self._call(
                    self._datazone.get_environment,
                    domainIdentifier=self._domain_id,
                    identifier=first["id"],
                )
                for resource in environment.get("provisionedResources", []):
                    if resource["name"] == "s3BucketPath":
                        path = resource["value"].removeprefix("s3://")
                        bucket, _, prefix = path.partition("/")
                        return bucket, prefix.strip("/")
        raise RemoteNotebookError(f"No S3 folder was found for the {self.project}.")

    @staticmethod
    async def _call(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        try:
            return await aws_call(func, *args, **kwargs)
        except (BotoCoreError, ClientError) as exc:
            raise RemoteNotebookError(str(exc)) from exc


def _parse(notebook: bytes) -> Any:
    try:
        return nbformat.reads(notebook.decode("utf-8"), as_version=4)
    except (ValueError, nbformat.ValidationError) as exc:
        raise RemoteNotebookError(f"Not a valid notebook: {exc}") from exc


def _dump(document: Any) -> bytes:
    content: str = nbformat.writes(document)
    return content.encode("utf-8")


def _add_recorder(document: Any, bucket: str, key: str) -> None:
    """Drop the saved outputs, and start with the cell that records new ones."""
    for cell in document.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    call = f"{_RECORDER_CALL}{json.dumps(bucket)}, {json.dumps(key)})\n"
    recorder = nbformat.v4.new_code_cell(_RECORDER.read_text(encoding="utf-8") + call)
    if (document.nbformat, document.nbformat_minor) < (4, 5):
        del recorder["id"]  # cells have ids only from 4.5 on
    document.cells.insert(0, recorder)


def _to_run(run: dict[str, Any], cells: list[CellRecord]) -> RemoteRun:
    return RemoteRun(
        run_id=run["id"],
        notebook_id=run["notebookId"],
        status=RemoteRunStatus(run["status"]),
        error=run.get("error", {}).get("message"),
        cells=cells,
    )
