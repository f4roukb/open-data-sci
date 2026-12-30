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

# Everything else the agent may install without asking the user. An entry must have
# wheels and leave the base packages' versions alone, and is documented in the
# python-environment skill. Names must be in canonical form (see ``canonicalize_name``).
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
    # Everyday tools: web pages, YAML, progress bars, tests, made-up data.
    "requests",
    "beautifulsoup4",
    "pyyaml",
    "tqdm",
    "pytest",
    "faker",
    # Data: larger or labelled arrays, file formats, validation, matching records.
    "dask",
    "xarray",
    "numba",
    "sympy",
    "h5py",
    "tables",
    "netcdf4",
    "zarr",
    "deltalake",
    "ibis-framework",
    "pandera",
    "great-expectations",
    "rapidfuzz",
    "splink",
    "datasets",
    "huggingface-hub",
    # Machine learning.
    "skrub",
    "feature-engine",
    "hdbscan",
    "mlxtend",
    "hmmlearn",
    "implicit",
    "mapie",
    "fairlearn",
    # Statistics: Bayesian, survival, everyday tests.
    "pymc",
    "arviz",
    "lifelines",
    "pingouin",
    # Time series.
    "darts",
    "mlforecast",
    "pmdarima",
    "arch",
    "tsfresh",
    "ruptures",
    "stumpy",
    # Text.
    "spacy",
    "nltk",
    "gensim",
    "wordcloud",
    # Images and sound.
    "pillow",
    "opencv-python-headless",
    "scikit-image",
    "imageio",
    "librosa",
    "soundfile",
    # Maps and places.
    "geopandas",
    "shapely",
    "pyproj",
    "rasterio",
    "folium",
    "h3",
    # Charts, tables and apps.
    "altair",
    "bokeh",
    "plotnine",
    "holoviews",
    "datashader",
    "great-tables",
    "streamlit",
    "dash",
    "gradio",
    "panel",
    # Documents.
    "python-docx",
    "python-pptx",
    "pypdf",
    "pdfplumber",
    "pymupdf",
    "reportlab",
    "jinja2",
    "tabulate",
    # Optimisation and simulation.
    "cvxpy",
    "ortools",
    "pulp",
    "pyomo",
    "simpy",
    # Finance, networks and the sciences.
    "quantlib",
    "pyportfolioopt",
    "igraph",
    "biopython",
    "scanpy",
    "rdkit",
    "astropy",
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
    "pymssql",
    "oracledb",
    "trino",
    "boto3",
    "botocore",
    "s3fs",
    "gcsfs",
    "sagemaker",
)

# Installed on demand too, but only when ``deep_learning`` is enabled.
_ON_DEMAND_DEEP_LEARNING_PACKAGES: tuple[str, ...] = (
    # They need PyTorch, or are a framework of their own.
    "accelerate",
    "bertopic",
    "diffusers",
    "easyocr",
    "keras",
    "lightning",
    "neuralforecast",
    "peft",
    "tensorflow",
    "timm",
    "torch-geometric",
    "torchaudio",
    "torchmetrics",
    "torchvision",
    # What runs a trained model on an NPU, which the sandbox opens only then.
    "onnxruntime",  # Apple's Neural Engine, through Core ML
    "onnx",
    "onnxscript",  # with onnx, what PyTorch needs to export a model to ONNX
    "openvino",  # Intel NPUs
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

_WITH_DEEP_LEARNING_ONLY = DEEP_LEARNING_PACKAGES | _names(_ON_DEMAND_DEEP_LEARNING_PACKAGES)


def trusted_packages(*, deep_learning: bool) -> frozenset[str]:
    """Names the agent may install without asking the user; deep-learning ones only
    when *deep_learning*."""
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

    Raises:
        UntrustedRequirementError: One can't be installed even with it. It isn't a
            plain PyPI requirement (name, optional extras and version specifiers):
            URLs, paths, VCS references and installer flags are not. Or it needs
            the deep-learning option, which is off.
    """
    if not requirements:
        raise UntrustedRequirementError("No packages were requested.")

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
        elif name in _WITH_DEEP_LEARNING_ONLY:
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
