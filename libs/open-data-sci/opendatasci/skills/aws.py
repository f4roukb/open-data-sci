"""S3SkillStore — Agent Skills stored in an S3 bucket (requires the ``aws`` extra)."""

from typing import Any, override

from botocore.exceptions import ClientError

from opendatasci._utils.aws_utils import aws_call, aws_client
from opendatasci._utils.s3_utils import is_missing_key, normalize_key
from opendatasci.entities.modes import OpenDataSciMode
from opendatasci.entities.skills import Skill, SkillFile
from opendatasci.skills.base import SKILL_FILE, BaseSkillStore

__all__ = ["S3SkillStore"]


class S3SkillStore(BaseSkillStore):
    """Loads Agent Skills from ``s3://<bucket>/<tenant_id>/<prefix>``.

    Each skill is a folder holding a ``SKILL.md`` (``<prefix><skill-name>/SKILL.md``);
    folders without one are ignored. Skills not found in S3 are looked up in
    *fallback*; S3 wins on name clashes.

    Args:
        bucket: Bucket holding the skills.
        tenant_id: Leading key segment isolating one tenant's skills.
        prefix: Key prefix of the skills folder within the tenant.
        client: A boto3 S3 client; defaults to a client from the default credentials.
        fallback: Store consulted for skills missing from S3, e.g.
            ``DesktopSkillStore()`` for the built-in skills.
        mode: Only offer the skills available in this mode, the fallback's
            included; ``None`` offers every skill.
    """

    def __init__(
        self,
        *,
        bucket: str,
        tenant_id: str,
        prefix: str = "skills/",
        client: Any | None = None,
        fallback: BaseSkillStore | None = None,
        mode: OpenDataSciMode | None = None,
    ) -> None:
        super().__init__(mode)
        self._bucket = bucket
        self._root = f"{tenant_id}/{prefix}"
        self._client: Any = client if client is not None else aws_client("s3")
        self._fallback = fallback

    @override
    async def _list_skills(self) -> dict[str, Skill]:
        skills = await self._fallback.list_skills() if self._fallback else {}
        for name in await aws_call(self._names):
            skill = await self._read_skill(name)
            if skill is not None:
                skills[name] = skill
        return skills

    @override
    async def _load(self, name: str) -> Skill | None:
        skill = await self._read_skill(name)
        if skill is None and self._fallback is not None:
            return await self._fallback.load(name)
        return skill

    @override
    async def _load_file(self, skill: str, path: str) -> SkillFile | None:
        if await self._read_skill(skill) is None:
            return await self._fallback.load_file(skill, path) if self._fallback else None
        norm = normalize_key(path)
        if norm is None or norm == ".":
            return None
        data = await self._get(f"{self._root}{skill}/{norm}")
        if data is None:
            return None
        try:
            return SkillFile(skill=skill, path=path, content=data.decode("utf-8"))
        except UnicodeDecodeError:
            return None

    async def _read_skill(self, name: str) -> Skill | None:
        if "/" in name or name in ("", ".", ".."):
            return None
        data = await self._get(f"{self._root}{name}/{SKILL_FILE}")
        if data is None:
            return None
        return Skill.parse(name, data.decode("utf-8"))

    async def _get(self, key: str) -> bytes | None:
        def get() -> bytes | None:
            try:
                response = self._client.get_object(Bucket=self._bucket, Key=key)
            except ClientError as e:
                if is_missing_key(e):
                    return None
                raise
            return bytes(response["Body"].read())

        return await aws_call(get)

    def _names(self) -> list[str]:
        """Return the names of the folders under the root holding a ``SKILL.md``."""
        paginator = self._client.get_paginator("list_objects_v2")
        names = []
        for page in paginator.paginate(Bucket=self._bucket, Prefix=self._root):
            for obj in page.get("Contents", []):
                name, _, rest = obj["Key"][len(self._root) :].partition("/")
                if rest == SKILL_FILE:
                    names.append(name)
        return sorted(names)
