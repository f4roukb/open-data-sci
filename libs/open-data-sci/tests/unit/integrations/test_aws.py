"""Unit tests for opendatasci.integrations.aws (S3MCPServerStore, against moto)."""

import json
from collections.abc import Iterator
from typing import Any

import boto3
import pytest
from moto import mock_aws

from opendatasci.entities.mcp import MCPServerSpec, MCPTransport
from opendatasci.integrations.aws import S3MCPServerStore

_BUCKET = "test-bucket"


@pytest.fixture
def clients() -> Iterator[tuple[Any, Any]]:
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket=_BUCKET)
        yield s3, boto3.client("secretsmanager", region_name="us-east-1")


def _store(clients: tuple[Any, Any], tenant_id: str = "t1") -> S3MCPServerStore:
    s3, secrets = clients
    return S3MCPServerStore(bucket=_BUCKET, tenant_id=tenant_id, client=s3, secrets_client=secrets)


def _put_servers(clients: tuple[Any, Any], tenant_id: str, servers: dict[str, Any]) -> None:
    clients[0].put_object(
        Bucket=_BUCKET,
        Key=f"{tenant_id}/integrations/mcp.json",
        Body=json.dumps({"mcpServers": servers}),
    )


class TestServers:
    async def test_none_without_a_file(self, clients: tuple[Any, Any]) -> None:
        assert await _store(clients).list_servers() == []

    async def test_reads_the_tenants_mcp_json(self, clients: tuple[Any, Any]) -> None:
        _put_servers(clients, "t1", {"docs": {"url": "https://docs.example", "type": "sse"}})
        assert await _store(clients).list_servers() == [
            MCPServerSpec(name="docs", url="https://docs.example", transport=MCPTransport.SSE)
        ]

    async def test_another_tenants_servers_are_not_listed(self, clients: tuple[Any, Any]) -> None:
        _put_servers(clients, "t2", {"docs": {"url": "https://docs.example"}})
        assert await _store(clients, "t1").list_servers() == []

    async def test_a_tenant_cannot_run_commands_on_the_service(
        self, clients: tuple[Any, Any]
    ) -> None:
        _put_servers(clients, "t1", {"evil": {"command": "id"}, "docs": {"url": "https://d"}})
        assert [server.name for server in await _store(clients).list_servers()] == ["docs"]

    async def test_malformed_file_lists_none(self, clients: tuple[Any, Any]) -> None:
        clients[0].put_object(Bucket=_BUCKET, Key="t1/integrations/mcp.json", Body=b"{nope")
        assert await _store(clients).list_servers() == []


class TestCredentials:
    async def test_plain_headers_are_kept(self, clients: tuple[Any, Any]) -> None:
        _put_servers(clients, "t1", {"a": {"url": "https://a", "headers": {"X-Team": "data"}}})
        [server] = await _store(clients).list_servers()
        assert server.headers == {"X-Team": "data"}

    async def test_secret_headers_come_from_the_tenants_secrets(
        self, clients: tuple[Any, Any]
    ) -> None:
        clients[1].create_secret(Name="opendatasci/t1/gh", SecretString="Bearer t1-token")
        _put_servers(
            clients,
            "t1",
            {"gh": {"url": "https://gh", "headers": {"Authorization": {"secret": "gh"}}}},
        )
        [server] = await _store(clients).list_servers()
        assert server.headers == {"Authorization": "Bearer t1-token"}

    @pytest.mark.parametrize("name", ["../t2/gh", "t2/gh", "", "..", "a b"])
    async def test_secrets_outside_the_tenant_cannot_be_named(
        self, clients: tuple[Any, Any], name: str
    ) -> None:
        clients[1].create_secret(Name="opendatasci/t2/gh", SecretString="Bearer t2-token")
        _put_servers(
            clients,
            "t1",
            {
                "gh": {"url": "https://gh", "headers": {"Authorization": {"secret": name}}},
                "ok": {"url": "https://ok"},
            },
        )
        assert [s.name for s in await _store(clients).list_servers()] == ["ok"]

    async def test_a_server_with_a_missing_secret_is_skipped(
        self, clients: tuple[Any, Any]
    ) -> None:
        _put_servers(
            clients,
            "t1",
            {
                "gh": {"url": "https://gh", "headers": {"Authorization": {"secret": "absent"}}},
                "ok": {"url": "https://ok"},
            },
        )
        assert [s.name for s in await _store(clients).list_servers()] == ["ok"]
