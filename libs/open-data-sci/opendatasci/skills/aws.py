"""S3SkillStore — Agent Skills stored in an S3 bucket (requires the ``aws`` extra)."""

from typing import Any, override

from botocore.exceptions import ClientError

from opendatasci._utils.aws_utils import aws_call, aws_client
from opendatasci._utils.s3_utils import is_missing_key, normalize_key
from opendatasci.entities.modes import OpenDataSciMode
from opendatasci.entities.skills import Skill, SkillFile
from opendatasci.skills.base import SKILL_FILE, BaseSkillStore, parse_skill

__all__ = ["S3SkillStore"]


class S3SkillStore(BaseSkillStore):
    """A tenant's skills in S3, each in ``s3://<bucket>/<tenant_id>/<prefix><name>/``.

    Args:
        bucket: The bucket.
        tenant_id: The tenant.
        prefix: The folder of the tenant's skills.
        client: A boto3 S3 client. One with the default credentials when omitted.
        fallback: Where to find the skills that aren't in S3, e.g.
            ``DesktopSkillStore()`` for the built-in ones.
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
        return parse_skill(name, data)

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
