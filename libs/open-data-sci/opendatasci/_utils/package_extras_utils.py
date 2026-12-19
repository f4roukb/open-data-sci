import importlib.util
from functools import lru_cache

# Import names of the deep-learning frameworks.
DEEP_LEARNING_IMPORT_NAMES: tuple[str, ...] = (
    "torch",
    "jax",
    "transformers",
    "sentence_transformers",
)


def install_command(extra: str) -> str:
    """The command that installs OpenDataSci with *extra*."""
    return f"pip install 'open-data-sci[{extra}]'"


@lru_cache(maxsize=1)
def host_has_deep_learning_framework() -> bool:
    """Whether a deep-learning framework is importable by the host interpreter itself.

    Checked via ``find_spec`` (not a real import), and cached, so this can't
    itself trigger a slow or side-effectful import of a multi-hundred-MB
    framework just to answer the question.
    """
    return any(importlib.util.find_spec(name) is not None for name in DEEP_LEARNING_IMPORT_NAMES)
