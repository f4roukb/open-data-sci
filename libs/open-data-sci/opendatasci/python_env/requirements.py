"""Which packages the agent's environment starts with, and which it may install."""

from collections.abc import Collection, Sequence
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

LOCK_DIR = Path(__file__).parent / "locks"


def _read_requirements(name: str) -> tuple[str, ...]:
    lines = (line.strip() for line in (LOCK_DIR / name).read_text(encoding="utf-8").splitlines())
    return tuple(line for line in lines if line and not line.startswith("#"))


# Installed when the environment is created, so the common case never waits on a download.
BASE_REQUIREMENTS: tuple[str, ...] = _read_requirements("base.in")

# Added on top of the base set only when ``deep_learning`` is enabled in the config.
DEEP_LEARNING_REQUIREMENTS: tuple[str, ...] = _read_requirements("deep-learning.in")

# What else the agent may install without asking the user. Keep it short: tools most
# data scientists use, which they would tire of approving; for any other, one approval
# is little to ask. An entry must have wheels, leave the base packages' versions alone
# and be documented in the python-environment skill. Names must be in canonical form
# (see ``canonicalize_name``).
_ON_DEMAND_PACKAGES: tuple[str, ...] = (
    # Machine learning.
    "lightgbm",
    "xgboost",
    "catboost",
    "optuna",
    "shap",
    "imbalanced-learn",
    "umap-learn",
    "mlflow",
    # Everyday tools: web pages, YAML, progress bars, tests, pictures, templates, tables.
    "requests",
    "beautifulsoup4",
    "pyyaml",
    "tqdm",
    "pytest",
    "pillow",
    "jinja2",
    "tabulate",
    "pyarrow",
    # The usual choice for a common kind of data or output.
    "prophet",
    "networkx",
    "nltk",
    "spacy",
    "geopandas",
    "folium",
    "altair",
    "streamlit",
    "python-docx",
    "python-pptx",
    "pypdf",
    # For the sites the sandbox may reach by default.
    "yfinance",
    "huggingface-hub",
    "datasets",
)

# The same, but only when ``deep_learning`` is enabled.
_ON_DEMAND_DEEP_LEARNING_PACKAGES: tuple[str, ...] = (
    "torchvision",
    "torchaudio",
    "accelerate",
    "peft",
    # What runs a trained model on an NPU, which the sandbox opens only then.
    "onnxruntime",  # Apple's Neural Engine, through Core ML
    "onnx",
    "onnxscript",  # with onnx, what PyTorch needs to export a model to ONNX
    "openvino",  # Intel NPUs
)

# Refused unless ``deep_learning`` is enabled, and then installed once the user approves:
# they need PyTorch, or are a framework of their own.
_UNTRUSTED_DEEP_LEARNING_PACKAGES: tuple[str, ...] = (
    "bertopic",
    "diffusers",
    "easyocr",
    "keras",
    "lightning",
    "neuralforecast",
    "tensorflow",
    "timm",
    "torch-geometric",
    "torchmetrics",
)


def _names(requirements: Sequence[str]) -> frozenset[str]:
    return frozenset(canonicalize_name(Requirement(spec).name) for spec in requirements)


DEEP_LEARNING_PACKAGES: frozenset[str] = _names(DEEP_LEARNING_REQUIREMENTS)

# What a new environment may start with, by name.
PREINSTALLED_PACKAGES: frozenset[str] = _names(BASE_REQUIREMENTS) | DEEP_LEARNING_PACKAGES

TRUSTED_PACKAGES: frozenset[str] = _names(
    (
        *BASE_REQUIREMENTS,
        *DEEP_LEARNING_REQUIREMENTS,
        *_ON_DEMAND_PACKAGES,
        *_ON_DEMAND_DEEP_LEARNING_PACKAGES,
    )
)

_WITH_DEEP_LEARNING_ONLY = DEEP_LEARNING_PACKAGES | _names(
    (*_ON_DEMAND_DEEP_LEARNING_PACKAGES, *_UNTRUSTED_DEEP_LEARNING_PACKAGES)
)


def trusted_packages(*, deep_learning: bool) -> frozenset[str]:
    """The packages the agent may install without asking the user.

    Args:
        deep_learning: Whether to include the deep-learning ones.

    Returns:
        Their names, in canonical form (``scikit-learn``).
    """
    if deep_learning:
        return TRUSTED_PACKAGES
    return TRUSTED_PACKAGES - _WITH_DEEP_LEARNING_ONLY


class UntrustedRequirementError(ValueError):
    """A requested package is not a plain PyPI requirement, or the user hasn't approved it."""


def untrusted_requirements(
    requirements: Sequence[str], trusted: Collection[str] = TRUSTED_PACKAGES
) -> list[str]:
    """Those of *requirements* for a package that isn't *trusted*: installing one
    needs the user's approval.

    Args:
        requirements: E.g. ``["xgboost", "somelib>=2"]``.
        trusted: The packages that need none, e.g. from :func:`trusted_packages`.

    Raises:
        UntrustedRequirementError: One can't be installed even with it. It isn't a
            plain PyPI requirement (name, optional extras and version specifiers):
            URLs, paths, VCS references and installer flags are not. Or it needs
            the deep-learning option, which is off.
    """
    if not requirements:
        raise UntrustedRequirementError("No packages were requested.")

    deep_learning = DEEP_LEARNING_PACKAGES <= set(trusted)
    invalid: list[str] = []
    need_deep_learning: list[str] = []
    untrusted: list[str] = []
    for spec in requirements:
        try:
            requirement = Requirement(spec)
        except InvalidRequirement:
            invalid.append(spec)
            continue
        name = canonicalize_name(requirement.name)
        if requirement.url is not None:
            invalid.append(spec)
        elif name in trusted:
            continue
        elif name in _WITH_DEEP_LEARNING_ONLY and not deep_learning:
            need_deep_learning.append(spec)
        else:
            untrusted.append(spec)

    if invalid:
        raise UntrustedRequirementError(
            f"Not allowed: {_listed(invalid)}. Only plain PyPI requirements can be installed: "
            "a name, with optional extras and version specifiers."
        )
    if need_deep_learning:
        raise UntrustedRequirementError(
            f"Not allowed: {_listed(need_deep_learning)}. "
            "The deep-learning option, which the user has off, is needed for it."
        )
    return untrusted


def _listed(requirements: Sequence[str]) -> str:
    return ", ".join(map(repr, requirements))


def lock_file(*, deep_learning: bool) -> Path:
    """The pinned packages a new environment starts with.

    The lock files are resolved ahead of time (``make pyenv-lock``) from the
    ``.in`` files beside them, for OpenDataSci's Python on every platform, so
    creating an environment never has to resolve anything.
    """
    return LOCK_DIR / ("deep-learning.txt" if deep_learning else "base.txt")
