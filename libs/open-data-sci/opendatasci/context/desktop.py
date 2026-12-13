"""File-based context stores backed by the workspace's ``.opendatasci`` directory."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Self

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci._utils.hash_utils import hash_path
from opendatasci.context import okf
from opendatasci.context.base import BaseContextStore, Concept, ConceptKind
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

logger = logging.getLogger(__name__)

_KNOWLEDGE_DIR = "knowledge"
_DATASETS_DIR = "datasets"


class DesktopContextStore(BaseContextStore):
    """File-based context store for a single desktop workspace.

    Persists dataset notes and profile cards (keyed by the dataset's content
    hash).  All data lives
    under the workspace's ``.opendatasci`` directory.

    Notes and profile cards form an Open Knowledge Format bundle in
    ``.opendatasci/knowledge/`` (see :mod:`opendatasci.context.okf`)::

        knowledge/
        ├── index.md                       # lists every concept below
        └── datasets/<content-hash>/
            ├── profile.md                 # type: Dataset Profile
            └── notes.md                   # type: Dataset Notes

    Args:
        workspace_path: Root directory of the active workspace.  Relative
            dataset paths are resolved against this directory.
    """

    def __init__(self, workspace_path: Path) -> None:
        self._workspace_path = workspace_path
        self._root = workspace_path / OPENDATASCI_DIRNAME

    # ── BaseContextStore: session ────────────────────────────────────

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[Self, None]:
        self._root.mkdir(parents=True, exist_ok=True)
        yield self

    @property
    def root(self) -> Path:
        """The workspace's ``.opendatasci`` directory, where this store keeps its files."""
        return self._root

    # ── Internal storage paths ───────────────────────────────────────────────

    @property
    def _knowledge_root(self) -> Path:
        return self.root / _KNOWLEDGE_DIR

    # ── BaseContextStore: dataset storage ─────────────────────────────────────

    async def _resolve(self, dataset_path: str) -> tuple[str, str]:
        p = Path(dataset_path)
        path = (self._workspace_path / p).resolve() if not p.is_absolute() else p.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {path}")
        return str(path), await hash_path(path)

    def _resource(self, path: str) -> str:
        """Return *path* relative to the workspace, or absolute if outside it."""
        workspace = self._workspace_path.resolve()
        dataset = Path(path).resolve()
        if dataset.is_relative_to(workspace):
            return dataset.relative_to(workspace).as_posix()
        return str(dataset)

    def _concept_path(self, hash_hex: str, kind: ConceptKind) -> Path:
        return self._knowledge_root / _DATASETS_DIR / hash_hex / f"{kind}.md"

    async def _read_concept(self, hash_hex: str, kind: ConceptKind) -> Concept | None:
        path = self._concept_path(hash_hex, kind)
        if not path.exists():
            return None
        return split_frontmatter(path.read_text(encoding="utf-8"))

    async def _write_concept(
        self, hash_hex: str, kind: ConceptKind, meta: dict[str, Any], body: str
    ) -> str:
        path = self._concept_path(hash_hex, kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(join_frontmatter(meta, body), encoding="utf-8")
        self._write_index()
        return str(path)

    def _write_index(self) -> None:
        concepts = []
        for path in self._knowledge_root.rglob("*.md"):
            if path.name in (okf.INDEX_FILE, okf.LOG_FILE):
                continue
            relative = path.relative_to(self._knowledge_root).as_posix()
            meta, _ = split_frontmatter(path.read_text(encoding="utf-8"))
            if meta.get("type"):
                concepts.append((relative, meta))
        (self._knowledge_root / okf.INDEX_FILE).write_text(
            okf.render_index(concepts), encoding="utf-8"
        )
