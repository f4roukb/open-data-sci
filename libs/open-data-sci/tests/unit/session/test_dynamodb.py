"""Unit tests for DynamoDBSessionManager, against moto's in-memory DynamoDB."""

import uuid
from collections.abc import Iterator
from typing import Any

import boto3
import pytest
from moto import mock_aws

from opendatasci.session.dynamodb import DynamoDBSessionManager, create_table

_TABLE = "sessions"


@pytest.fixture
def client() -> Iterator[Any]:
    with mock_aws():
        client = boto3.client("dynamodb", region_name="us-east-1")
        create_table(client, _TABLE)
        yield client


def _manager(client: Any, tenant_id: str = "t1", session_id: str = "s1") -> DynamoDBSessionManager:
    return DynamoDBSessionManager(
        table_name=_TABLE, tenant_id=tenant_id, session_id=session_id, client=client
    )


async def test_get_current_thread_raises_when_session_has_no_threads(client: Any) -> None:
    with pytest.raises(LookupError):
        await _manager(client).get_current_thread()


async def test_create_thread_returns_uuid_that_becomes_current(client: Any) -> None:
    manager = _manager(client)
    thread_id = await manager.create_thread()
    assert isinstance(thread_id, uuid.UUID)
    assert await manager.get_current_thread() == thread_id


async def test_newest_thread_is_current(client: Any) -> None:
    manager = _manager(client)
    await manager.create_thread()
    newest = await manager.create_thread()
    assert await manager.get_current_thread() == newest


async def test_get_or_create_thread_creates_once(client: Any) -> None:
    manager = _manager(client)
    first = await manager.get_or_create_thread()
    assert await manager.get_or_create_thread() == first


async def test_state_is_shared_through_the_table(client: Any) -> None:
    thread_id = await _manager(client).create_thread()
    assert await _manager(client).get_current_thread() == thread_id


async def test_item_layout(client: Any) -> None:
    thread_id = await _manager(client).create_thread()
    items = client.scan(TableName=_TABLE)["Items"]
    assert len(items) == 1
    item = items[0]
    assert item["pk"] == {"S": "t1#s1"}
    assert item["sk"]["S"].endswith(f"#{thread_id}")
    assert item["sk"]["S"].startswith(item["created_at"]["S"])
    assert item["thread_id"] == {"S": str(thread_id)}


async def test_sessions_are_isolated(client: Any) -> None:
    await _manager(client, session_id="s1").create_thread()
    with pytest.raises(LookupError):
        await _manager(client, session_id="s2").get_current_thread()


async def test_tenants_are_isolated(client: Any) -> None:
    a = await _manager(client, tenant_id="a").create_thread()
    with pytest.raises(LookupError):
        await _manager(client, tenant_id="b").get_current_thread()
    b = await _manager(client, tenant_id="b").create_thread()
    assert a != b
    assert await _manager(client, tenant_id="a").get_current_thread() == a
    assert await _manager(client, tenant_id="b").get_current_thread() == b
