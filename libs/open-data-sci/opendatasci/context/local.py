"""File-based context stores backed by the workspace's ``.opendatasci`` directory."""

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime as _datetime
from datetime import timezone
from pathlib import Path
from typing import Any, AsyncGenerator, Self

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter
from opendatasci._utils.hash_utils import hash_path
from opendatasci.context import okf
from opendatasci.context.base import BaseContextStore
from opendatasci.context.plans import Plan

logger = logging.getLogger(__name__)

OPENDATASCI_DIRNAME = ".opendatasci"

_KNOWLEDGE_DIR = "knowledge"
_NOTES_FILE = "notes.md"
_PROFILE_FILE = "profile.md"
_PLANS_DIR = "plans"


class LocalContextStore(BaseContextStore):
    """File-based context store for a single local workspace.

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

    # ── BaseContextStore: root ──────────────────────────────────────

    @property
    def root(self) -> Path:
        return self._root

    # ── Internal storage paths ───────────────────────────────────────────────

    @property
    def _knowledge_root(self) -> Path:
        return self.root / _KNOWLEDGE_DIR

    def _dataset_dir(self, hash_hex: str) -> Path:
        return self._knowledge_root / "datasets" / hash_hex

    @property
    def _plans_root(self) -> Path:
        return self.root / _PLANS_DIR

    # ── Internal OKF concept storage ──────────────────────────────────────────

    @staticmethod
    def _read_concept(path: Path) -> tuple[dict[str, Any], str] | None:
        if not path.exists():
            return None
        return split_frontmatter(path.read_text(encoding="utf-8"))

    def _write_concept(self, path: Path, meta: dict[str, Any], body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(join_frontmatter(meta, body), encoding="utf-8")
        self._write_index()

    def _write_index(self) -> None:
        concepts = []
        for path in self._knowledge_root.rglob("*.md"):
            relative = path.relative_to(self._knowledge_root).as_posix()
            if path.name in ("index.md", "log.md"):
                continue
            meta, _ = split_frontmatter(path.read_text(encoding="utf-8"))
            if meta.get("type"):
                concepts.append((relative, meta))
        (self._knowledge_root / "index.md").write_text(okf.render_index(concepts), encoding="utf-8")

    def _save_concept(
        self, path: Path, dataset: Path, hash_hex: str, type: str, title: str, body: str
    ) -> None:
        existing = self._read_concept(path)
        meta = okf.concept(
            existing[0] if existing else {},
            type=type,
            title=title,
            resource=self._resource(dataset),
            content_hash=hash_hex,
            now=_datetime.now(timezone.utc),
        )
        self._write_concept(path, meta, body)

    def _load_notes(self, hash_hex: str) -> str | None:
        concept = self._read_concept(self._dataset_dir(hash_hex) / _NOTES_FILE)
        return concept[1] if concept else None

    def _load_profile(self, hash_hex: str) -> str | None:
        concept = self._read_concept(self._dataset_dir(hash_hex) / _PROFILE_FILE)
        return concept[1] if concept else None

    @staticmethod
    def _with_notices(header: str, concept: tuple[dict[str, Any], str]) -> str:
        meta, body = concept
        found = okf.notices(meta, _datetime.now(timezone.utc))
        status = f"> **Status:** {'; '.join(found)}\n\n" if found else ""
        return f"{header}\n\n{status}{body}"

    # ── BaseContextStore interface ──────────────────────────────────

    async def read_dataset_info(self, dataset_path: str) -> str:
        """Return combined dataset info for *dataset_path*: profile card (if any) and session notes."""
        path = self._resolve_dataset_path(dataset_path)
        folder = self._dataset_dir(await hash_path(path))

        notes = self._read_concept(folder / _NOTES_FILE)
        if notes is None:
            text = f"# DATASET NOTES: {path.name}\n\n_No notes recorded yet._\n"
        else:
            text = self._with_notices("# DATASET NOTES", notes)

        profile = self._read_concept(folder / _PROFILE_FILE)
        if profile is not None:
            profile_text = self._with_notices("# DATASET PROFILING", profile)
            return profile_text.rstrip() + "\n\n---\n\n" + text
        return text

    async def update_dataset_info(
        self,
        dataset_path: str,
        update: str,
        merge: bool = True,
    ) -> str:
        """Persist dataset notes for *dataset_path* and return the path to the stored notes file."""
        path = self._resolve_dataset_path(dataset_path)
        hash_hex = await hash_path(path)

        existing = self._load_notes(hash_hex) if merge else None
        if existing and existing.strip():
            new_content = existing.rstrip() + "\n\n" + update.strip() + "\n"
        else:
            new_content = update.strip() + "\n"

        notes_path = self._dataset_dir(hash_hex) / _NOTES_FILE
        self._save_concept(
            notes_path, path, hash_hex, okf.NOTES_TYPE, f"Notes on {path.name}", new_content
        )
        return str(notes_path)

    async def get_profile_info(self, dataset_path: str) -> tuple[str, str, str | None]:
        """Return ``(resolved_path, content_hash, existing_profile_or_None)`` for *dataset_path*."""
        path = self._resolve_dataset_path(dataset_path)
        hash_hex = await hash_path(path)
        return str(path), hash_hex, self._load_profile(hash_hex)

    async def save_dataset_profile(self, dataset_path: str, hash_hex: str, content: str) -> None:
        """Persist a completed profile card for the dataset at *dataset_path*."""
        dataset = Path(dataset_path)
        self._save_concept(
            self._dataset_dir(hash_hex) / _PROFILE_FILE,
            dataset,
            hash_hex,
            okf.PROFILE_TYPE,
            f"Profile of {dataset.name}",
            content,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _resolve_dataset_path(self, dataset_path: str) -> Path:
        p = Path(dataset_path)
        path = (self._workspace_path / p).resolve() if not p.is_absolute() else p.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {path}")
        return path

    def _resource(self, dataset: Path) -> str:
        """Return *dataset*'s path relative to the workspace, or absolute if outside it."""
        workspace = self._workspace_path.resolve()
        dataset = dataset.resolve()
        if dataset.is_relative_to(workspace):
            return dataset.relative_to(workspace).as_posix()
        return str(dataset)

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
        now = _datetime.now(timezone.utc)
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
