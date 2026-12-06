"""Abstract base classes for the agent's context stores."""

from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timezone
from typing import Any, Self

from opendatasci.context import okf
from opendatasci.context.plans import Plan

Concept = tuple[dict[str, Any], str]
"""An OKF concept as ``(frontmatter, body)``."""


class BaseContextStore(ABC):
    """Context store for dataset notes, profile cards, and session plans.

    Dataset notes and profile cards persist across agent sessions and are keyed
    by the dataset's content hash; stores keep them as Open Knowledge Format
    concepts (:mod:`opendatasci.context.okf`).  Plans are scoped to a session
    and keyed by ``session_id``.
    """

    @abstractmethod
    def session(self) -> AbstractAsyncContextManager[Self]:
        """Return an async context manager that manages this store's lifecycle."""
        ...

    @abstractmethod
    async def read_dataset_info(self, dataset_path: str) -> str:
        """Return combined dataset info: profile card (if any) + session notes."""
        ...

    @abstractmethod
    async def update_dataset_info(
        self,
        dataset_path: str,
        update: str,
        merge: bool = True,
    ) -> str:
        """Persist dataset notes and return the path to the stored notes file."""
        ...

    @abstractmethod
    async def get_profile_info(self, dataset_path: str) -> tuple[str, str, str | None]:
        """Return ``(resolved_path, content_hash, existing_profile_or_None)`` for *dataset_path*."""
        ...

    @abstractmethod
    async def save_dataset_profile(self, dataset_path: str, hash_hex: str, content: str) -> None:
        """Persist a completed profile card for the dataset at *dataset_path*.

        *dataset_path* and *hash_hex* are the resolved path and content hash
        returned by :meth:`get_profile_info`.
        """
        ...

    @abstractmethod
    async def get_current_plan(self, session_id: str) -> Plan | None:
        """Return the most recent plan for *session_id*, or ``None``."""
        ...

    @abstractmethod
    async def save_plan(self, session_id: str, content: str) -> None:
        """Persist a new plan with *content* for *session_id*."""
        ...

    @abstractmethod
    async def clear_plans(self, session_id: str) -> None:
        """Delete every persisted plan for *session_id*."""
        ...


def append_notes(existing: str | None, update: str) -> str:
    """Return the notes body after appending *update* to *existing* notes."""
    if existing and existing.strip():
        return existing.rstrip() + "\n\n" + update.strip() + "\n"
    return update.strip() + "\n"


def render_dataset_info(name: str, notes: Concept | None, profile: Concept | None) -> str:
    """Render what :meth:`BaseContextStore.read_dataset_info` returns.

    The profile card (if any) comes first, then the notes, each headed by the
    OKF notices a reader should see before trusting it.
    """
    if notes is None:
        text = f"# DATASET NOTES: {name}\n\n_No notes recorded yet._\n"
    else:
        text = _with_notices("# DATASET NOTES", notes)
    if profile is None:
        return text
    return _with_notices("# DATASET PROFILING", profile).rstrip() + "\n\n---\n\n" + text


def _with_notices(header: str, concept: Concept) -> str:
    meta, body = concept
    found = okf.notices(meta, datetime.now(timezone.utc))
    status = f"> **Status:** {'; '.join(found)}\n\n" if found else ""
    return f"{header}\n\n{status}{body}"
