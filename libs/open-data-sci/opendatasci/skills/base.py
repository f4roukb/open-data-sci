"""Skills in the open Agent Skills format (https://agentskills.io/specification).

A skill is a folder holding a ``SKILL.md`` file — YAML frontmatter (``name``,
``description``, ...) followed by Markdown instructions — plus any bundled
files (``references/``, ``scripts/``, ``assets/``) the instructions point to.
"""

from abc import ABC, abstractmethod

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel


class Skill(FrozenStrictBaseModel):
    """A skill's ``SKILL.md``, injected into the system prompt when active.

    Attributes:
        name: Unique skill identifier — the skill's folder name.
        description: What the skill does and when to use it (frontmatter).
        content: The Markdown body of ``SKILL.md``, without its frontmatter.
    """

    name: str
    description: str = ""
    content: str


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
    """Registry of the skills available to the agent."""

    @abstractmethod
    async def list_skills(self) -> dict[str, Skill]:
        """Return all available skills keyed by name."""

    @abstractmethod
    async def load(self, name: str) -> Skill | None:
        """Return the skill called *name*, or ``None`` if not found."""

    @abstractmethod
    async def load_file(self, skill: str, path: str) -> SkillFile | None:
        """Return the text file at *path* inside *skill*, or ``None``.

        *path* is relative to the skill's folder. Paths escaping the folder,
        missing files and non-text files all yield ``None``.
        """
