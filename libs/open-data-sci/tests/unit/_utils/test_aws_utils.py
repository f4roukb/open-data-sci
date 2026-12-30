"""Unit tests for opendatasci._utils.aws_utils."""

import asyncio
import threading

import pytest

from opendatasci._utils.aws_utils import AWS_MAX_WORKERS, aws_call, aws_client


class TestAwsCall:
    async def test_returns_the_result(self) -> None:
        def call(a: int, *, b: int) -> int:
            return a + b

        assert await aws_call(call, 1, b=2) == 3

    async def test_raises_the_error(self) -> None:
        def call() -> None:
            raise KeyError("x")

        with pytest.raises(KeyError):
            await aws_call(call)

    async def test_runs_on_the_aws_pool_not_asyncios(self) -> None:
        # Blocking AWS calls don't take threads from other to_thread users.
        name = await aws_call(lambda: threading.current_thread().name)
        assert name.startswith("opendatasci-aws")
        assert not (await asyncio.to_thread(lambda: threading.current_thread().name)).startswith(
            "opendatasci-aws"
        )

    async def test_the_pool_is_bounded(self) -> None:
        names = await asyncio.gather(
            *(aws_call(lambda: threading.current_thread().name) for _ in range(AWS_MAX_WORKERS * 3))
        )
        assert len(set(names)) <= AWS_MAX_WORKERS


class TestAwsClient:
    def test_has_a_connection_for_every_thread(self) -> None:
        client = aws_client("s3", region_name="us-east-1")
        assert client.meta.config.max_pool_connections == AWS_MAX_WORKERS
        assert client.meta.region_name == "us-east-1"
