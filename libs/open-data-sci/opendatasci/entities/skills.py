"""Skills, as the agent loads them."""

from opendatasci._utils.frontmatter import split_frontmatter
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.entities.modes import OpenDataSciMode

MODES_METADATA_KEY = "app-modes"
"""``metadata`` entry listing, space-separated, the only modes a skill is available in."""


class Skill(FrozenStrictBaseModel):
    """A skill: what its ``SKILL.md`` says.

    Attributes:
        name: Unique skill identifier — the skill's folder name.
        description: What the skill does and when to use it (frontmatter).
        content: The Markdown body of ``SKILL.md``, without its frontmatter.
        modes: The only modes the skill is available in (``metadata.app-modes``);
            empty for every mode.
    """

    name: str
    description: str = ""
    content: str
    modes: frozenset[OpenDataSciMode] = frozenset()

    @classmethod
    def parse(cls, name: str, text: str) -> "Skill":
        """Build the skill called *name* from the text of its ``SKILL.md``.

        Args:
            name: The skill's name, that of its folder.
            text: The file's text, frontmatter included.

        Raises:
            ValueError: If ``metadata.app-modes`` names an unknown mode.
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
