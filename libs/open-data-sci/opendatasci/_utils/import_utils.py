"""Importing by name."""

from importlib import import_module
from typing import Any


def import_function(path: str) -> Any:
    """The function named ``"module:function"``, importing its module."""
    module, name = path.split(":")
    return getattr(import_module(module), name)
