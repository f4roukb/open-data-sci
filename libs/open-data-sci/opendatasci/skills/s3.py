"""S3SkillStore — Agent Skills stored in an S3 bucket (requires the ``aws`` extra)."""

import asyncio
import posixpath
from typing import Any, override

import boto3
from botocore.exceptions import ClientError

from opendatasci._utils.frontmatter import split_frontmatter
from opendatasci.skills.base import BaseSkillStore, Skill, SkillFile

_SKILL_FILE = "SKILL.md"


class S3SkillStore(BaseSkillStore):
    """Loads Agent Skills from ``s3://<bucket>/<tenant_id>/<prefix>``.

    Each skill is a folder holding a ``SKILL.md`` (``<prefix><skill-name>/SKILL.md``);
    folders without one are ignored. Skills not found in S3 are looked up in
    *fallback*; S3 wins on name clashes.

    Args:
        bucket: Bucket holding the skills.
        tenant_id: Leading key segment isolating one tenant's skills.
        prefix: Key prefix of the skills folder within the tenant.
        client: A boto3 S3 client; defaults to ``boto3.client("s3")``.
        fallback: Store consulted for skills missing from S3, e.g.
            ``LocalSkillStore()`` for the built-in skills.
    """

    def __init__(
        self,
        *,
        bucket: str,
        tenant_id: str,
        prefix: str = "skills/",
        client: Any | None = None,
        fallback: BaseSkillStore | None = None,
    ) -> None:
        self._bucket = bucket
        self._root = f"{tenant_id}/{prefix}"
        self._client: Any = client if client is not None else boto3.client("s3")
        self._fallback = fallback

    @override
    async def list_skills(self) -> dict[str, Skill]:
        skills = await self._fallback.list_skills() if self._fallback else {}
        for name in await asyncio.to_thread(self._names):
            skill = await self._read_skill(name)
            if skill is not None:
                skills[name] = skill
        return skills

    @override
    async def load(self, name: str) -> Skill | None:
        skill = await self._read_skill(name)
        if skill is None and self._fallback is not None:
            return await self._fallback.load(name)
        return skill

    @override
    async def load_file(self, skill: str, path: str) -> SkillFile | None:
        if await self._read_skill(skill) is None:
            return await self._fallback.load_file(skill, path) if self._fallback else None
        norm = posixpath.normpath(path)
        if norm.startswith("/") or norm == "." or norm == ".." or norm.startswith("../"):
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
        data = await self._get(f"{self._root}{name}/{_SKILL_FILE}")
        if data is None:
            return None
        meta, body = split_frontmatter(data.decode("utf-8"))
        description = meta.get("description")
        return Skill(
            name=name, description=description if isinstance(description, str) else "", content=body
        )

    async def _get(self, key: str) -> bytes | None:
        def get() -> bytes | None:
            try:
                response = self._client.get_object(Bucket=self._bucket, Key=key)
            except ClientError as e:
                if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                    return None
                raise
            return bytes(response["Body"].read())

        return await asyncio.to_thread(get)

    def _names(self) -> list[str]:
        """Return the names of the folders under the root holding a ``SKILL.md``."""
        paginator = self._client.get_paginator("list_objects_v2")
        names = []
        for page in paginator.paginate(Bucket=self._bucket, Prefix=self._root):
            for obj in page.get("Contents", []):
                name, _, rest = obj["Key"][len(self._root) :].partition("/")
                if rest == _SKILL_FILE:
                    names.append(name)
        return sorted(names)
