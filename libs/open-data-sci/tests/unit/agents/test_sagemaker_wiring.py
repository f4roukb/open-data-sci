"""The desktop agent's SageMaker project, from its config."""

from pathlib import Path

import pytest

from opendatasci.agents.agents_factory import create_desktop_agent
from opendatasci.configs import OpenDataSciConfig
from opendatasci.remote_notebooks.aws import SageMakerNotebookManager

_PROJECT = {"domain_id": "dzd-abc", "project_id": "p1", "region": "eu-west-1"}


def test_a_configured_project_gives_the_agent_a_runner(tmp_path: Path) -> None:
    config = OpenDataSciConfig(desktop={"sagemaker_project": _PROJECT})
    manager = create_desktop_agent(tmp_path, config=config)._remote_notebook_manager
    assert isinstance(manager, SageMakerNotebookManager)
    assert "p1" in manager.project and "eu-west-1" in manager.project


def test_no_project_no_runner(tmp_path: Path) -> None:
    assert create_desktop_agent(tmp_path)._remote_notebook_manager is None


def test_the_project_can_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    value = '{"domain_id": "dzd-abc", "project_id": "p1", "region": "eu-west-1"}'
    monkeypatch.setenv("OPENDATASCI_SAGEMAKER_PROJECT", value)
    project = OpenDataSciConfig().desktop.sagemaker_project
    assert project is not None and project.domain_id == "dzd-abc"
