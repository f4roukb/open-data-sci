import asyncio
import logging
from pathlib import Path
from typing import override

from opendatasci.configs import BUILTIN_SKILLS_DIRECTORY
from opendatasci.entities.modes import OpenDataSciMode
from opendatasci.entities.skills import Skill, SkillFile
from opendatasci.skills.base import SKILL_FILE, BaseSkillStore, parse_skill

__all__ = ["DesktopSkillStore"]

logger = logging.getLogger(__name__)


class DesktopSkillStore(BaseSkillStore):
    """Loads Agent Skills from directories on the desktop's filesystem.

    Each directory holds one folder per skill (``<dir>/<skill-name>/SKILL.md``);
    folders without a ``SKILL.md`` are ignored. Directories are scanned in
    order and later ones override earlier ones on name clashes.

    Args:
        paths: Ordered list of skills directories to scan. ``None`` loads only
            the built-in skills bundled with the package.
        mode: Only offer the skills available in this mode; ``None`` offers every skill.
    """

    def __init__(
        self, paths: list[Path] | None = None, *, mode: OpenDataSciMode | None = None
    ) -> None:
        super().__init__(mode)
        self._paths: list[Path] = paths if paths is not None else [BUILTIN_SKILLS_DIRECTORY]

    @override
    async def _list_skills(self) -> dict[str, Skill]:
        return await asyncio.to_thread(self._read_skills)

    def _read_skills(self) -> dict[str, Skill]:
        skills = {name: _read_skill(name, folder) for name, folder in self._folders().items()}
        return {name: skill for name, skill in skills.items() if skill is not None}

    @override
    async def _load(self, name: str) -> Skill | None:
        return await asyncio.to_thread(self._read_one_skill, name)

    def _read_one_skill(self, name: str) -> Skill | None:
        folder = self._folders().get(name)
        return _read_skill(name, folder) if folder is not None else None

    @override
    async def _load_file(self, skill: str, path: str) -> SkillFile | None:
        return await asyncio.to_thread(self._read_skill_file, skill, path)

    def _read_skill_file(self, skill: str, path: str) -> SkillFile | None:
        folder = self._folders().get(skill)
        if folder is None:
            return None
        root = folder.resolve()
        file = (root / path).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            return None
        try:
            content = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return None
        return SkillFile(skill=skill, path=path, content=content)

    def _folders(self) -> dict[str, Path]:
        """Map each skill name to its folder, later directories winning."""
        folders: dict[str, Path] = {}
        for directory in self._paths:
            if directory.is_dir():
                for sub in sorted(directory.iterdir()):
                    if (sub / SKILL_FILE).is_file():
                        folders[sub.name] = sub
        return folders


def _read_skill(name: str, folder: Path) -> Skill | None:
    try:
        data = (folder / SKILL_FILE).read_bytes()
    except OSError as exc:
        logger.warning("Skill %r left out: %s", name, exc)
        return None
    return parse_skill(name, data)
