"""The public API: the names in the ``__all__`` of the modules below.

``docs/index.md`` promises they keep their place, so moving or removing one
is a breaking change. Everything else may change at any time.
"""

import importlib

import pytest

PUBLIC_MODULES = [
    "opendatasci",
    "opendatasci.agents",
    "opendatasci.agents.desktop_sessions",
    "opendatasci.api.a2a",
    "opendatasci.aws_credentials",
    "opendatasci.communication",
    "opendatasci.communication.desktop",
    "opendatasci.computer_use",
    "opendatasci.configs",
    "opendatasci.context",
    "opendatasci.context.aws",
    "opendatasci.context.desktop",
    "opendatasci.human_inputs",
    "opendatasci.inboxes",
    "opendatasci.inboxes.desktop",
    "opendatasci.integrations",
    "opendatasci.integrations.aws",
    "opendatasci.memory.chat_memory",
    "opendatasci.memory.messages",
    "opendatasci.models",
    "opendatasci.notebooks",
    "opendatasci.notebooks.desktop",
    "opendatasci.python_env",
    "opendatasci.python_env.desktop",
    "opendatasci.sandbox",
    "opendatasci.sandbox.aws",
    "opendatasci.sandbox.desktop",
    "opendatasci.skills",
    "opendatasci.skills.aws",
    "opendatasci.skills.desktop",
    "opendatasci.streaming",
    "opendatasci.tasks",
    "opendatasci.tasks.aws",
    "opendatasci.tasks.desktop",
    "opendatasci.tasks.manager",
    "opendatasci.tools",
    "opendatasci.workspace",
    "opendatasci.workspace.aws",
    "opendatasci.workspace.desktop",
]


@pytest.mark.parametrize("module", PUBLIC_MODULES)
def test_every_declared_name_exists(module: str) -> None:
    imported = importlib.import_module(module)
    assert imported.__all__
    for name in imported.__all__:
        assert hasattr(imported, name), name
