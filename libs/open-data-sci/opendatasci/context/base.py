"""Abstract base classes for the agent's context stores."""

from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timezone
from pathlib import PurePath
from typing import Any, Literal, Self

from opendatasci._utils.text_utils import unquoted
from opendatasci.context import okf

Concept = tuple[dict[str, Any], str]
"""An OKF concept as ``(frontmatter, body)``."""

ConceptKind = Literal["notes", "profile"]
"""What a dataset concept holds: the agent's notes, or the dataset's profile card."""

_CONCEPT_TYPES: dict[ConceptKind, str] = {"notes": okf.NOTES_TYPE, "profile": okf.PROFILE_TYPE}
_CONCEPT_TITLES: dict[ConceptKind, str] = {
    "notes": "Notes on {name}",
    "profile": "Profile of {name}",
}


class BaseContextStore(ABC):
    """What agents know about datasets, from one conversation to the next: a profile
    of each, and notes.

    Both are found by the hash of the dataset's content, and kept as Open
    Knowledge Format concepts: a mapping of fields, and a Markdown text.
    """

    @abstractmethod
    def session(self) -> AbstractAsyncContextManager[Self]:
        """Open the store, for use in an ``async with``."""
        ...

    async def read_dataset_info(self, dataset_path: str) -> str:
        """All that is known about a dataset, as Markdown: its profile, if any, and the notes.

        Args:
            dataset_path: The dataset, relative to the workspace.

        Raises:
            FileNotFoundError: If there is no such dataset.
        """
        path, hash_hex = await self._resolve(dataset_path)
        return render_dataset_info(
            PurePath(path).name,
            notes=await self._read_concept(hash_hex, "notes"),
            profile=await self._read_profile(hash_hex),
        )

    async def update_dataset_info(self, dataset_path: str, update: str, merge: bool = True) -> str:
        """Save notes on a dataset.

        Args:
            dataset_path: The dataset, relative to the workspace.
            update: The notes, in Markdown.
            merge: Whether to add them to the existing notes, or replace those.

        Returns:
            Where they are stored.

        Raises:
            FileNotFoundError: If there is no such dataset.
        """
        path, hash_hex = await self._resolve(dataset_path)
        existing = await self._read_concept(hash_hex, "notes") if merge else None
        body = append_notes(existing[1] if existing else None, update)
        return await self._save_concept(path, hash_hex, "notes", body)

    async def get_profile_info(self, dataset_path: str) -> tuple[str, str, str | None]:
        """A dataset's full path, the hash of its content, and its profile or ``None``.

        Args:
            dataset_path: The dataset, relative to the workspace.
        """
        path, hash_hex = await self._resolve(dataset_path)
        profile = await self._read_profile(hash_hex)
        return path, hash_hex, profile[1] if profile else None

    async def _read_profile(self, hash_hex: str) -> Concept | None:
        profile = await self._read_concept(hash_hex, "profile")
        if profile is None:
            return None
        # Up to 0.3.0, cards were saved quoted. They may be wrong (a CSV file read with
        # the wrong separator, one sheet of several), so the dataset is profiled anew.
        return None if unquoted(profile[1]) != profile[1] else profile

    async def save_dataset_profile(self, dataset_path: str, hash_hex: str, content: str) -> None:
        """Save a dataset's profile.

        Args:
            dataset_path: Its full path, from :meth:`get_profile_info`.
            hash_hex: The hash of its content, from there too.
            content: The profile, in Markdown.
        """
        await self._save_concept(dataset_path, hash_hex, "profile", content)

    async def _save_concept(self, path: str, hash_hex: str, kind: ConceptKind, body: str) -> str:
        existing = await self._read_concept(hash_hex, kind)
        meta = okf.concept(
            existing[0] if existing else {},
            type=_CONCEPT_TYPES[kind],
            title=_CONCEPT_TITLES[kind].format(name=PurePath(path).name),
            resource=self._resource(path),
            content_hash=hash_hex,
            now=datetime.now(timezone.utc),
        )
        return await self._write_concept(hash_hex, kind, meta, body)

    # ── Storage, implemented by each store ──────────────────────────────────

    @abstractmethod
    async def _resolve(self, dataset_path: str) -> tuple[str, str]:
        """Return ``(resolved_path, content_hash)`` for *dataset_path*.

        Raises:
            FileNotFoundError: if there is no dataset at *dataset_path*.
        """
        ...

    @abstractmethod
    def _resource(self, path: str) -> str:
        """Return the OKF ``resource`` naming the dataset at resolved *path*."""
        ...

    @abstractmethod
    async def _read_concept(self, hash_hex: str, kind: ConceptKind) -> Concept | None:
        """Return the dataset's stored *kind* concept, or ``None``."""
        ...

    @abstractmethod
    async def _write_concept(
        self, hash_hex: str, kind: ConceptKind, meta: dict[str, Any], body: str
    ) -> str:
        """Store the dataset's *kind* concept and return where it is stored."""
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
