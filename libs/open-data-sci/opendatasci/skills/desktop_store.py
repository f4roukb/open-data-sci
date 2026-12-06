from pathlib import Path
from typing import override

from opendatasci.configs import BUILTIN_SKILLS_DIRECTORY, OpenDataSciMode
from opendatasci.skills.base import SKILL_FILE, BaseSkillStore, Skill, SkillFile

SKILL_LABELS: dict[str, str] = {
    "data-science": "Data Scientist",
    "competitive-data-science": "Competitive Data Scientist",
    "machine-learning": "Machine Learning Eng.",
    "quantitative-analysis": "Quantitative Analyst",
    "data-science-education": "Data Science Educator",
    "deep-learning": "Deep Learning Eng.",
    "python-environment": "Python Environment",
    "kaggle-com": "Kaggle",
    "arxiv-org": "arXiv",
    "huggingface-co": "Hugging Face",
    "github-com": "GitHub",
    "paperswithcode-com": "Papers with Code",
    "finance-yahoo-com": "Yahoo Finance",
}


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
        return {name: _read_skill(name, folder) for name, folder in self._folders().items()}

    @override
    async def _load(self, name: str) -> Skill | None:
        folder = self._folders().get(name)
        return _read_skill(name, folder) if folder is not None else None

    @override
    async def _load_file(self, skill: str, path: str) -> SkillFile | None:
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


def _read_skill(name: str, folder: Path) -> Skill:
    return Skill.parse(name, (folder / SKILL_FILE).read_text(encoding="utf-8"))
