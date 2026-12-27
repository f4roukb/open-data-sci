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

# Everything else the agent may install on demand. Each entry has a matching
# skill documenting it. Names must be in canonical form (see ``canonicalize_name``).
_ON_DEMAND_PACKAGES: tuple[str, ...] = (
    "mlflow",
    "optuna",
    "shap",
    "lightgbm",
    "xgboost",
    "catboost",
    "falcata",
    "prophet",
    "umap-learn",
    "imbalanced-learn",
    "category-encoders",
    "pyod",
    "networkx",
    "yfinance",
    "interpret",
    "pyarrow",
    # AutoML: searches over models and their settings (see the machine-learning skill).
    "flaml",
    "mljar-supervised",
    "statsforecast",
    # Database and cloud clients. On the desktop, query_database runs the SQLAlchemy
    # ones outside the sandbox; sandboxed code can't reach database servers.
    "sqlalchemy",
    "sqlalchemy-bigquery",
    "snowflake-sqlalchemy",
    "psycopg",
    "pymysql",
    "snowflake-connector-python",
    "google-cloud-bigquery",
    "clickhouse-connect",
    "boto3",
    "botocore",
    "s3fs",
    "sagemaker",
)

# Installed on demand too, but only when ``deep_learning`` is enabled, without
# which the sandbox doesn't open the NPU: what runs a trained model on one.
_NPU_PACKAGES: tuple[str, ...] = (
    "onnxruntime",  # Apple's Neural Engine, through Core ML
    "onnx",
    "onnxscript",  # with onnx, what PyTorch needs to export a model to ONNX
    "openvino",  # Intel NPUs
)


def _names(requirements: Sequence[str]) -> frozenset[str]:
    return frozenset(canonicalize_name(Requirement(spec).name) for spec in requirements)


DEEP_LEARNING_PACKAGES: frozenset[str] = _names(DEEP_LEARNING_REQUIREMENTS)

TRUSTED_PACKAGES: frozenset[str] = _names(
    (*BASE_REQUIREMENTS, *DEEP_LEARNING_REQUIREMENTS, *_ON_DEMAND_PACKAGES, *_NPU_PACKAGES)
)


def trusted_packages(*, deep_learning: bool) -> frozenset[str]:
    """Names the agent may install; deep-learning and NPU ones only when *deep_learning*."""
    if deep_learning:
        return TRUSTED_PACKAGES
    return TRUSTED_PACKAGES - DEEP_LEARNING_PACKAGES - _names(_NPU_PACKAGES)


class UntrustedRequirementError(ValueError):
    """A requested package is not a plain, trusted PyPI requirement."""


def validate_requirements(
    requirements: Sequence[str], trusted: Collection[str] = TRUSTED_PACKAGES
) -> list[str]:
    """Return *requirements* unchanged if every one is a plain PyPI requirement
    (name, optional extras and version specifiers) for a *trusted* package.

    URLs, paths, VCS references and installer flags are not valid requirement
    strings, so they fail to parse and are rejected along with unknown names.
    """
    if not requirements:
        raise UntrustedRequirementError("No packages were requested.")

    rejected: list[str] = []
    for spec in requirements:
        try:
            requirement = Requirement(spec)
        except InvalidRequirement:
            rejected.append(spec)
            continue
        if requirement.url is not None or canonicalize_name(requirement.name) not in trusted:
            rejected.append(spec)

    if rejected:
        raise UntrustedRequirementError(
            f"Not allowed: {', '.join(repr(r) for r in rejected)}. "
            "Only plain requirements for trusted packages can be installed."
        )
    return list(requirements)


def lock_file(*, deep_learning: bool) -> Path:
    """The pinned packages a new environment starts with.

    The lock files are resolved ahead of time (``make pyenv-lock``) from the
    ``.in`` files beside them, for OpenDataSci's Python on every platform, so
    creating an environment never has to resolve anything.
    """
    return LOCK_DIR / ("deep-learning.txt" if deep_learning else "base.txt")
