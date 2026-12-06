"""Which packages the agent's environment starts with, and which it may install."""

from collections.abc import Collection, Sequence

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

# Installed when the environment is created, so the common case never waits on a download.
BASE_REQUIREMENTS: tuple[str, ...] = (
    "numpy",
    "pandas[excel,parquet,feather]",
    "polars[calamine]",
    "duckdb",
    "scipy",
    "scikit-learn",
    "statsmodels",
    "matplotlib",
    "seaborn",
    "plotly",
    "lxml",
)

# Added on top of the base set only when ``deep_learning`` is enabled in the config.
DEEP_LEARNING_REQUIREMENTS: tuple[str, ...] = (
    "torch",
    "jax",
    "flax",
    "optax",
    "transformers",
    "sentence-transformers",
)

# Everything else the agent may install on demand. Each entry has a matching
# skill documenting it. Names must be in canonical form (see ``canonicalize_name``).
_ON_DEMAND_PACKAGES: tuple[str, ...] = (
    "mlflow",
    "optuna",
    "shap",
    "lightgbm",
    "xgboost",
    "catboost",
    "prophet",
    "umap-learn",
    "imbalanced-learn",
    "category-encoders",
    "pyod",
    "networkx",
    "yfinance",
    "interpret",
    "pyarrow",
    # Database and cloud clients: code execution has no network on the desktop,
    # so these serve code meant to run where the deployment allows it.
    "sqlalchemy",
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


def _names(requirements: Sequence[str]) -> frozenset[str]:
    return frozenset(canonicalize_name(Requirement(spec).name) for spec in requirements)


DEEP_LEARNING_PACKAGES: frozenset[str] = _names(DEEP_LEARNING_REQUIREMENTS)

TRUSTED_PACKAGES: frozenset[str] = _names(
    (*BASE_REQUIREMENTS, *DEEP_LEARNING_REQUIREMENTS, *_ON_DEMAND_PACKAGES)
)


def trusted_packages(*, deep_learning: bool) -> frozenset[str]:
    """Names the agent may install; the deep-learning frameworks only when *deep_learning*."""
    if deep_learning:
        return TRUSTED_PACKAGES
    return TRUSTED_PACKAGES - DEEP_LEARNING_PACKAGES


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


def default_base_requirements(*, deep_learning: bool) -> list[str]:
    """The packages a new environment starts with."""
    return [*BASE_REQUIREMENTS, *(DEEP_LEARNING_REQUIREMENTS if deep_learning else ())]
