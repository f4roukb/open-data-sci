"""Blocking boto3 calls from async code, on a thread pool of their own (requires the ``aws`` extra).

boto3 has no async API, so each call runs on a thread. These run on a bounded
pool shared by every AWS call, rather than asyncio's default pool, so a burst
of AWS calls neither starves other ``to_thread`` users nor grows without bound.
"""

import asyncio
import functools
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import boto3
from botocore.config import Config

AWS_MAX_WORKERS = 32
"""Threads for AWS calls, and connections in each client :func:`aws_client` makes."""


@functools.cache
def _executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=AWS_MAX_WORKERS, thread_name_prefix="opendatasci-aws")


async def aws_call[T](func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """``await`` the blocking ``func(*args, **kwargs)`` on the AWS thread pool."""
    return await asyncio.get_running_loop().run_in_executor(
        _executor(), functools.partial(func, *args, **kwargs)
    )


def aws_client(service: str, **kwargs: Any) -> Any:
    """A boto3 client with a connection for every AWS thread (botocore keeps 10 by default)."""
    return boto3.client(service, config=Config(max_pool_connections=AWS_MAX_WORKERS), **kwargs)
