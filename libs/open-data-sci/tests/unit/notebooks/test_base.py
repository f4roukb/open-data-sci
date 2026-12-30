"""Unit tests for opendatasci.notebooks.base."""

import nbformat
import pytest
from nbformat import NotebookNode

from opendatasci.notebooks.base import BaseNotebookManager, NotebookChangedError, notebook_name
from opendatasci.sandbox.base import BaseStatefulSandbox


class AlwaysChanged(BaseNotebookManager):
    """Notebooks that someone else saves every time before this manager does."""

    def __init__(self) -> None:
        super().__init__()
        self.saves = 0
        self.last: NotebookNode | None = None

    async def list_notebooks(self) -> list[str]:
        return []

    async def _load(self, name: str) -> tuple[NotebookNode, str]:
        raise FileNotFoundError(name)

    async def _save(
        self, name: str, notebook: NotebookNode, *, expected_version: str | None
    ) -> None:
        self.saves += 1
        self.last = notebook
        raise NotebookChangedError(name)

    async def _new_kernel(self, name: str) -> BaseStatefulSandbox:
        raise NotImplementedError


class TestNotebookName:
    @pytest.mark.parametrize(
        ("name", "expected"), [("churn", "churn.ipynb"), ("churn.ipynb", "churn.ipynb")]
    )
    def test_adds_the_suffix_once(self, name: str, expected: str) -> None:
        assert notebook_name(name) == expected

    @pytest.mark.parametrize("name", ["", ".hidden", "../x", "a/b", "a\\b"])
    def test_rejects_anything_but_a_plain_file_name(self, name: str) -> None:
        with pytest.raises(ValueError, match="notebook name"):
            notebook_name(name)


async def test_a_notebook_that_keeps_changing_is_given_up_on() -> None:
    manager = AlwaysChanged()
    with pytest.raises(NotebookChangedError, match="kept changing"):
        await manager.edit_cell("a", "1")
    assert manager.saves == 5


async def test_a_new_notebook_says_what_runs_it() -> None:
    manager = AlwaysChanged()
    with pytest.raises(NotebookChangedError):
        await manager.edit_cell("a", "1")
    assert manager.last is not None
    assert manager.last.metadata.kernelspec.name == "python3"
    assert manager.last.metadata.language_info.name == "python"
    nbformat.validate(manager.last)
