"""Skills in the open Agent Skills format (https://agentskills.io/specification).

A skill is a folder holding a ``SKILL.md`` file — YAML frontmatter (``name``,
``description``, ...) followed by Markdown instructions — plus any bundled
files (``references/``, ``scripts/``, ``assets/``) the instructions point to.
"""

from abc import ABC, abstractmethod

from opendatasci._utils.frontmatter import split_frontmatter
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.configs import OpenDataSciMode

SKILL_FILE = "SKILL.md"
"""The file that makes a folder a skill."""

MODES_METADATA_KEY = "opendatasci-modes"
"""``metadata`` entry listing, space-separated, the only modes a skill is available in."""


class Skill(FrozenStrictBaseModel):
    """A skill's ``SKILL.md``, injected into the system prompt when active.

    Attributes:
        name: Unique skill identifier — the skill's folder name.
        description: What the skill does and when to use it (frontmatter).
        content: The Markdown body of ``SKILL.md``, without its frontmatter.
        modes: The only modes the skill is available in (``metadata.opendatasci-modes``);
            empty for every mode.
    """

    name: str
    description: str = ""
    content: str
    modes: frozenset[OpenDataSciMode] = frozenset()

    @classmethod
    def parse(cls, name: str, text: str) -> "Skill":
        """Build the skill called *name* from the text of its ``SKILL.md``.

        Raises:
            ValueError: If ``metadata.opendatasci-modes`` names an unknown mode.
        """
        meta, body = split_frontmatter(text)
        description = meta.get("description")
        metadata = meta.get("metadata")
        modes = metadata.get(MODES_METADATA_KEY, "") if isinstance(metadata, dict) else ""
        return cls(
            name=name,
            description=description if isinstance(description, str) else "",
            content=body,
            modes=frozenset(OpenDataSciMode(mode) for mode in str(modes).split()),
        )

    def available_in(self, mode: OpenDataSciMode) -> bool:
        """Whether the skill is available to an agent running in *mode*."""
        return not self.modes or mode in self.modes


class SkillFile(FrozenStrictBaseModel):
    """A text file bundled with a skill (e.g. ``references/guide.md``).

    Attributes:
        skill: Name of the skill the file belongs to.
        path: Path of the file relative to the skill's folder.
        content: The file's text.
    """

    skill: str
    path: str
    content: str


class BaseSkillStore(ABC):
    """Registry of the skills available to the agent.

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
