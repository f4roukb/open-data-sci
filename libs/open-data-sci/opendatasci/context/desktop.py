"""File-based context stores backed by the workspace's ``.opendatasci`` directory."""

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Self

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci._utils.hash_utils import hash_path
from opendatasci.context import okf
from opendatasci.context.base import BaseContextStore, Concept, ConceptKind
from opendatasci.context.plans import Plan
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

logger = logging.getLogger(__name__)

_KNOWLEDGE_DIR = "knowledge"
_DATASETS_DIR = "datasets"
_PLANS_DIR = "plans"


class DesktopContextStore(BaseContextStore):
    """File-based context store for a single desktop workspace.

    Persists dataset notes and profile cards (keyed by the dataset's content
    hash) as well as session plans (keyed by ``session_id``).  All data lives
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

    @property
    def _plans_root(self) -> Path:
        return self.root / _PLANS_DIR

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

    # ── BaseContextStore: plans ───────────────────────────────────────────────

    async def get_current_plan(self, session_id: str) -> Plan | None:
        """Return the most recent plan for this session if it exists, and otherwise None."""
        if self._plans_root.exists():
            files = sorted(self._plans_root.glob(f"{session_id}_*.json"))
            if files:
                try:
                    data = json.loads(files[-1].read_text(encoding="utf-8"))
                    return Plan(content=data["content"], metadata=data.get("metadata", {}))
                except (OSError, ValueError, KeyError):
                    logger.warning("Could not read plan file: %s", files[-1], exc_info=True)
        return None

    async def save_plan(self, session_id: str, content: str) -> None:
        """Persist a new plan for *session_id*."""
        self._plans_root.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
        path = self._plans_root / f"{session_id}_{stamp}.json"
        plan = Plan(content=content, metadata={"created_at": now.isoformat()})
        try:
            path.write_text(
                json.dumps({"content": plan.content, "metadata": plan.metadata}),
                encoding="utf-8",
            )
        except OSError:
            logger.warning("Could not write plan file: %s", path, exc_info=True)
            return
        self.prune()

    async def clear_plans(self, session_id: str) -> None:
        """Delete every persisted plan for *session_id*."""
        if not self._plans_root.exists():
            return
        for path in self._plans_root.glob(f"{session_id}_*.json"):
            try:
                path.unlink()
            except OSError:
                logger.warning("Could not delete plan file: %s", path, exc_info=True)

    def prune(self) -> None:
        if not self._plans_root.exists():
            return
        by_session: dict[str, list[Path]] = {}
        for p in self._plans_root.glob("*.json"):
            sid = p.stem.partition("_")[0]
            if not sid:
                continue
            by_session.setdefault(sid, []).append(p)
        for files in by_session.values():
            files.sort(key=lambda f: f.name)
            for stale in files[:-1]:
                try:
                    stale.unlink()
                except OSError:
                    logger.exception("Could not delete stale plan file: %s", stale)
