"""Skills in the open Agent Skills format (https://agentskills.io/specification).

A skill is a folder holding a ``SKILL.md`` file — YAML frontmatter (``name``,
``description``, ...) followed by Markdown instructions — plus any bundled
files (``references/``, ``scripts/``, ``assets/``) the instructions point to.
"""

import logging
from abc import ABC, abstractmethod

from opendatasci.entities.modes import OpenDataSciMode
from opendatasci.entities.skills import Skill, SkillFile

SKILL_FILE = "SKILL.md"
"""The file that makes a folder a skill."""

logger = logging.getLogger(__name__)


def parse_skill(name: str, data: bytes) -> Skill | None:
    """The skill called *name*, from the contents of its ``SKILL.md``, or ``None``
    (logged) if it can't be read: the other skills are still offered."""
    try:
        return Skill.parse(name, data.decode("utf-8"))
    except ValueError as exc:
        logger.warning("Skill %r left out: %s", name, exc)
        return None


class BaseSkillStore(ABC):
    """The skills an agent has.

    Subclasses say where they are kept (:meth:`_list_skills`, :meth:`_load`,
    :meth:`_load_file`); this class leaves out those not made for *mode*.

    Args:
        mode: Only offer the skills available in this mode; ``None`` offers every skill.
    """

    def __init__(self, mode: OpenDataSciMode | None = None) -> None:
        self._mode = mode

    async def list_skills(self) -> dict[str, Skill]:
        """Return all available skills keyed by name."""
        return {name: s for name, s in (await self._list_skills()).items() if self._offers(s)}

    async def load(self, name: str) -> Skill | None:
        """Return the skill called *name*, or ``None`` if not found."""
        skill = await self._load(name)
        return skill if skill is not None and self._offers(skill) else None

    async def load_file(self, skill: str, path: str) -> SkillFile | None:
        """Return the text file at *path* inside *skill*, or ``None``.

        *path* is relative to the skill's folder. Paths escaping the folder,
        missing files and non-text files all yield ``None``.
        """
        return await self._load_file(skill, path) if await self.load(skill) else None

    def _offers(self, skill: Skill) -> bool:
        return self._mode is None or skill.available_in(self._mode)

    @abstractmethod
    async def _list_skills(self) -> dict[str, Skill]:
        """Return every stored skill keyed by name, whatever its modes."""

    @abstractmethod
    async def _load(self, name: str) -> Skill | None:
        """Return the stored skill called *name*, or ``None``."""

    @abstractmethod
    async def _load_file(self, skill: str, path: str) -> SkillFile | None:
        """Return the text file at *path* inside the stored *skill*, or ``None``."""
