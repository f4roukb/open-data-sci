"""Unit tests for opendatasci.remote_notebooks.aws: S3 is moto's; DataZone, which moto
doesn't cover, is a fake whose requests are checked against boto3's own API model."""

import json
from collections.abc import Iterator
from typing import Any

import boto3
import nbformat
import pytest
from botocore.validate import validate_parameters
from IPython.core.interactiveshell import InteractiveShell
from moto import mock_aws

from opendatasci.remote_notebooks import aws
from opendatasci.remote_notebooks.aws import SageMakerNotebookManager
from opendatasci.remote_notebooks.base import RemoteNotebookError, RemoteRunStatus

_BUCKET = "project-bucket"


class FakeDataZone:
    def __init__(self, model: Any) -> None:
        self._model = model
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.notebook_states = [{"status": "SYNC_IN_PROGRESS"}, {"status": "ACTIVE"}]
        self.run: dict[str, Any] = {}
        self.export: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        operation = "".join(part.title() for part in name.split("_"))

        def call(**kwargs: Any) -> dict[str, Any]:
            validate_parameters(kwargs, self._model.operation_model(operation).input_shape)
            self.calls.append((name, kwargs))
            response: dict[str, Any] = getattr(self, f"on_{name}")(**kwargs)
            return response

        return call

    def requests(self, name: str) -> list[dict[str, Any]]:
        return [kwargs for called, kwargs in self.calls if called == name]

    def on_list_environment_blueprints(self, name: str, **_: Any) -> dict[str, Any]:
        return {"items": [{"id": name}]}

    def on_list_environments(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs["environmentBlueprintIdentifier"] == "Tooling":
            return {"items": []}
        return {"items": [{"id": "later", "deploymentOrder": 2}, {"id": "e", "deploymentOrder": 1}]}

    def on_get_environment(self, identifier: str, **_: Any) -> dict[str, Any]:
        assert identifier == "e"
        path = {"name": "s3BucketPath", "value": f"s3://{_BUCKET}/dom/proj/dev/", "type": "x"}
        return {"provisionedResources": [path]}

    def on_start_notebook_import(self, **_: Any) -> dict[str, Any]:
        return {"notebookId": "nb1", "status": "SYNC_IN_PROGRESS"}

    def on_get_notebook(self, **_: Any) -> dict[str, Any]:
        return self.notebook_states.pop(0)

    def on_list_notebooks(self, **kwargs: Any) -> dict[str, Any]:
        if "nextToken" in kwargs:
            return {"items": [{"id": "n2", "name": "old"}]}
        return {"items": [{"id": "n1", "name": "churn"}], "nextToken": "t"}

    def on_start_notebook_export(self, **_: Any) -> dict[str, Any]:
        return {"id": "exp1", "status": "IN_PROGRESS"}

    def on_get_notebook_export(self, **_: Any) -> dict[str, Any]:
        return self.export

    def on_start_notebook_run(self, **kwargs: Any) -> dict[str, Any]:
        self.run = {
            "id": "run1",
            "notebookId": kwargs["notebookIdentifier"],
            "owningProjectId": kwargs["owningProjectIdentifier"],
            "status": "QUEUED",
            "metadata": kwargs["metadata"],
        }
        return self.run

    def on_get_notebook_run(self, **_: Any) -> dict[str, Any]:
        return self.run

    def on_stop_notebook_run(self, **_: Any) -> dict[str, Any]:
        return {"status": "STOPPING"}


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Iterator[boto3.Session]:
    monkeypatch.setattr(aws, "_TRANSFER_POLL_SECONDS", 0)
    with mock_aws():
        session = boto3.Session("test", "test", region_name="us-east-1")
        session.client("s3").create_bucket(Bucket=_BUCKET)
        yield session


@pytest.fixture
def datazone(session: boto3.Session) -> FakeDataZone:
    return FakeDataZone(session.client("datazone").meta.service_model)


@pytest.fixture
def manager(session: boto3.Session, datazone: FakeDataZone) -> SageMakerNotebookManager:
    manager = SageMakerNotebookManager(domain_id="dzd_1", project_id="proj1", session=session)
    manager._datazone = datazone
    return manager


def _notebook(*sources: str) -> bytes:
    cells = [nbformat.v4.new_code_cell(source) for source in sources]
    for cell in cells:
        cell.outputs = [nbformat.v4.new_output("stream", text="local rows")]
    return nbformat.writes(nbformat.v4.new_notebook(cells=cells)).encode()


async def _start(manager: SageMakerNotebookManager, *sources: str, **kwargs: Any) -> Any:
    arguments = {"instance_type": None, "timeout_minutes": 60, **kwargs}
    return await manager.start_run("train", _notebook(*sources), **arguments)


def _uploaded(session: boto3.Session, datazone: FakeDataZone) -> Any:
    location = datazone.requests("start_notebook_import")[0]["sourceLocation"]["s3"]
    key = location.removeprefix(f"s3://{_BUCKET}/")
    assert key.startswith("dom/proj/dev/opendatasci/")
    body = session.client("s3").get_object(Bucket=_BUCKET, Key=key)["Body"].read()
    return nbformat.reads(body.decode(), as_version=4)


async def test_start_imports_the_notebook_then_runs_it(
    manager: SageMakerNotebookManager, session: boto3.Session, datazone: FakeDataZone
) -> None:
    run = await _start(manager, "1 + 1", instance_type="sc.m5.xlarge", timeout_minutes=90)
    assert (run.run_id, run.notebook_id, run.status) == ("run1", "nb1", RemoteRunStatus.QUEUED)
    [request] = datazone.requests("start_notebook_run")
    assert request["computeConfiguration"] == {"instanceType": "sc.m5.xlarge"}
    assert request["timeoutConfiguration"] == {"runTimeoutInMinutes": 90}
    assert len(datazone.requests("get_notebook")) == 2  # waited for the import

    recorder, cell = _uploaded(session, datazone).cells
    assert "_opendatasci_record(" in recorder.source
    assert cell.source == "1 + 1"
    assert cell.outputs == []  # what the sample gave locally isn't uploaded


async def test_without_an_instance_type_the_service_chooses(
    manager: SageMakerNotebookManager, datazone: FakeDataZone
) -> None:
    await _start(manager, "1")
    assert "computeConfiguration" not in datazone.requests("start_notebook_run")[0]


async def test_a_failed_import_says_why_and_runs_nothing(
    manager: SageMakerNotebookManager, datazone: FakeDataZone
) -> None:
    datazone.notebook_states = [{"status": "SYNC_FAILED", "error": {"message": "too many cells"}}]
    with pytest.raises(RemoteNotebookError, match="too many cells"):
        await _start(manager, "1")
    assert not datazone.requests("start_notebook_run")


async def test_what_is_not_a_notebook_is_refused(manager: SageMakerNotebookManager) -> None:
    with pytest.raises(RemoteNotebookError, match="Not a valid notebook"):
        await manager.start_run("x", b"hello", instance_type=None, timeout_minutes=60)


async def test_notebooks_of_older_formats_stay_valid(
    manager: SageMakerNotebookManager, session: boto3.Session, datazone: FakeDataZone
) -> None:
    old = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("1")])
    del old.cells[0]["id"]
    old.nbformat_minor = 4
    await manager.start_run("x", json.dumps(old).encode(), instance_type=None, timeout_minutes=60)
    nbformat.validate(_uploaded(session, datazone))


async def test_the_cells_outputs_and_errors_come_back(
    manager: SageMakerNotebookManager,
    session: boto3.Session,
    datazone: FakeDataZone,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs the uploaded notebook in a real IPython shell, as the service would."""
    run = await _start(manager, "x = 2", "print('rows', x)\nx * 21", "1 / 0")
    assert (await manager.get_run(run.run_id)).cells == []

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    InteractiveShell.clear_instance()
    shell = InteractiveShell.instance()
    try:
        for cell in _uploaded(session, datazone).cells:
            shell.run_cell(cell.source)
    finally:
        InteractiveShell.clear_instance()

    datazone.run |= {"status": "FAILED", "error": {"message": "Cell 4 failed"}}
    run = await manager.get_run(run.run_id)
    assert (run.status, run.error) == (RemoteRunStatus.FAILED, "Cell 4 failed")
    first, second, third = run.cells
    assert (first.cell, first.text, first.error) == (1, "", None)
    assert second.text.startswith("rows 2\n") and second.text.count("42") == 1
    assert third.error is not None and "ZeroDivisionError" in third.error


@pytest.mark.parametrize("change", [{"metadata": {}}, {"owningProjectId": "other"}])
async def test_other_peoples_runs_are_neither_read_nor_stopped(
    manager: SageMakerNotebookManager, datazone: FakeDataZone, change: dict[str, Any]
) -> None:
    await _start(manager, "1")
    datazone.run |= change
    with pytest.raises(RemoteNotebookError, match="not started by OpenDataSci"):
        await manager.get_run("run1")
    with pytest.raises(RemoteNotebookError, match="not started by OpenDataSci"):
        await manager.stop_run("run1")
    assert not datazone.requests("stop_notebook_run")


async def test_stop_stops_the_run(
    manager: SageMakerNotebookManager, datazone: FakeDataZone
) -> None:
    await _start(manager, "1")
    await manager.stop_run("run1")
    assert datazone.requests("stop_notebook_run")[0]["identifier"] == "run1"


async def test_list_follows_the_pages(manager: SageMakerNotebookManager) -> None:
    assert [n.name for n in await manager.list_notebooks()] == ["churn", "old"]


async def test_an_upload_keeps_the_notebook_as_it_is_and_runs_nothing(
    manager: SageMakerNotebookManager, session: boto3.Session, datazone: FakeDataZone
) -> None:
    uploaded = await manager.upload_notebook("churn", _notebook("1 + 1"))
    assert (uploaded.notebook_id, uploaded.name) == ("nb1", "churn")
    [cell] = _uploaded(session, datazone).cells
    assert (cell.source, cell.outputs[0].text) == ("1 + 1", "local rows")
    assert not datazone.requests("start_notebook_run")


async def test_a_downloaded_run_comes_without_the_recorder(
    manager: SageMakerNotebookManager, session: boto3.Session, datazone: FakeDataZone
) -> None:
    await _start(manager, "1 + 1")
    location = datazone.requests("start_notebook_import")[0]["sourceLocation"]["s3"]
    datazone.export = {"status": "SUCCEEDED", "outputLocation": {"s3": {"uri": location}}}
    content = await manager.download_notebook("nb1")
    [cell] = nbformat.reads(content.decode(), as_version=4).cells
    assert cell.source == "1 + 1"
    assert datazone.requests("start_notebook_export")[0]["owningProjectIdentifier"] == "proj1"


async def test_a_failed_export_says_why(
    manager: SageMakerNotebookManager, datazone: FakeDataZone
) -> None:
    datazone.export = {"status": "FAILED", "error": {"message": "no access"}}
    with pytest.raises(RemoteNotebookError, match="no access"):
        await manager.download_notebook("nb1")
