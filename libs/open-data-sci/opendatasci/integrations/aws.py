"""S3MCPServerStore — each tenant's MCP servers in S3 (requires the ``aws`` extra)."""

import json
import logging
import re
from typing import Any, override

from botocore.exceptions import ClientError

from opendatasci._utils.aws_utils import aws_call, aws_client
from opendatasci._utils.s3_utils import is_missing_key
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.integrations.base import BaseMCPServerStore, parse_mcp_servers

__all__ = ["S3MCPServerStore"]

logger = logging.getLogger(__name__)

# Characters Secrets Manager allows in a name, except "/": a name can't leave
# the tenant's folder.
_SECRET_NAME = re.compile(r"[A-Za-z0-9_+=.@-]+")


class S3MCPServerStore(BaseMCPServerStore):
    """Reads a tenant's servers from ``s3://<bucket>/<tenant_id>/<key>``.

    The file has the desktop's ``mcp.json`` format. Credentials stay out of it:
    a header given as ``{"secret": "<name>"}`` takes the value of the Secrets
    Manager secret ``<secret_prefix><tenant_id>/<name>``, read on every
    listing so rotated secrets apply on the next turn. A name can't contain
    ``/``, so a tenant's file can only use that tenant's secrets::

        {"mcpServers": {"github": {
            "url": "https://api.githubcopilot.com/mcp/",
            "headers": {"Authorization": {"secret": "github"}}
        }}}

    A server whose secret can't be read is left out, and a missing or
    malformed file lists none; both are logged.

    Args:
        bucket: Bucket holding the files.
        tenant_id: Leading key segment and secret folder isolating one tenant.
        key: Key of the file within the tenant.
        secret_prefix: Leads every secret name.
        client: A boto3 S3 client; defaults to a client from the default credentials.
        secrets_client: A boto3 Secrets Manager client; defaults to
            a client from the default credentials.
    """

    def __init__(
        self,
        *,
        bucket: str,
        tenant_id: str,
        key: str = "integrations/mcp.json",
        secret_prefix: str = "opendatasci/",
        client: Any | None = None,
        secrets_client: Any | None = None,
    ) -> None:
        self._bucket = bucket
        self._key = f"{tenant_id}/{key}"
        self._secret_root = f"{secret_prefix}{tenant_id}/"
        self._client: Any = client if client is not None else aws_client("s3")
        self._secrets: Any = (
            secrets_client if secrets_client is not None else aws_client("secretsmanager")
        )

    @override
    async def list_servers(self) -> list[MCPServerSpec]:
        return await aws_call(self._list_servers)

    def _list_servers(self) -> list[MCPServerSpec]:
        try:
            body = self._client.get_object(Bucket=self._bucket, Key=self._key)["Body"].read()
        except ClientError as error:
            if is_missing_key(error):
                return []
            raise
        try:
            data = json.loads(body)
        except ValueError:
            data = None
        entries = data.get("mcpServers", {}) if isinstance(data, dict) else None
        if not isinstance(entries, dict):
            logger.warning("s3://%s/%s is not a valid mcp.json", self._bucket, self._key)
            return []
        resolved = {}
        for name, entry in entries.items():
            try:
                resolved[name] = self._with_secrets(entry)
            except (ValueError, ClientError) as error:
                logger.warning("MCP server %r left out: %s", name, error)
        return parse_mcp_servers({"mcpServers": resolved})

    def _with_secrets(self, entry: Any) -> Any:
        """*entry* with each ``{"secret": name}`` header replaced by the secret's value."""
        if not isinstance(entry, dict) or not isinstance(entry.get("headers"), dict):
            return entry
        headers = {}
        for header, value in entry["headers"].items():
            if isinstance(value, dict):
                name = value.get("secret")
                if (
                    not isinstance(name, str)
                    or not _SECRET_NAME.fullmatch(name)
                    or name in (".", "..")
                ):
                    raise ValueError(f"header {header!r} names no secret of this tenant")
                value = self._secrets.get_secret_value(SecretId=self._secret_root + name)[
                    "SecretString"
                ]
            headers[header] = value
        return {**entry, "headers": headers}
