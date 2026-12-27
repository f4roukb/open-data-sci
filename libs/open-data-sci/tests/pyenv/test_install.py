"""Install the managed Python environment's lock files for real (needs network, slow).

Run with ``make test-pyenv``: a plain ``pytest`` skips this folder. The full
deep-learning install downloads several GB, so it runs only with
``OPENDATASCI_TEST_DEEP_LEARNING=1``; every platform's install is still
checked without downloading anything.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import uv
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.python_env.requirements import (
    BASE_REQUIREMENTS,
    DEEP_LEARNING_REQUIREMENTS,
    lock_file,
)

# The environment is created from OpenDataSci's own interpreter.
PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"

# (uv's --python-platform, extra environment). torch needs macOS 14 on Apple
# Silicon and has no Intel Mac wheels, so deep learning isn't offered there.
PLATFORMS = {
    "linux-x86_64": ("x86_64-manylinux_2_28", {}),
    "linux-aarch64": ("aarch64-manylinux_2_28", {}),
    "macos-arm64": ("aarch64-apple-darwin", {"MACOSX_DEPLOYMENT_TARGET": "14.0"}),
    "macos-x86_64": ("x86_64-apple-darwin", {}),
}
CASES = [
    pytest.param(platform, deep_learning, id=f"{platform}-{'dl' if deep_learning else 'base'}")
    for platform in PLATFORMS
    for deep_learning in (False, True)
    if not (platform == "macos-x86_64" and deep_learning)
]

# Each library imports and does one basic thing.
SMOKE_TEST = """
import duckdb, lxml, matplotlib, numpy, pandas, plotly, polars, scipy, seaborn, sklearn, statsmodels
matplotlib.use("Agg")
df = pandas.DataFrame({"x": [1, 2, 3]})
df.to_excel("t.xlsx", index=False)
assert pandas.read_excel("t.xlsx")["x"].tolist() == [1, 2, 3]
assert polars.read_excel("t.xlsx")["x"].to_list() == [1, 2, 3]
df.to_parquet("t.parquet")
assert duckdb.sql("select sum(x) from 't.parquet'").fetchall() == [(6,)]
print("ok")
"""


@pytest.mark.parametrize(("platform", "deep_learning"), CASES)
def test_the_lock_installs_on_every_platform(
    platform: str, deep_learning: bool, tmp_path: Path
) -> None:
    """Every pinned package has a wheel for the platform (nothing is downloaded)."""
    python_platform, extra_env = PLATFORMS[platform]
    result = subprocess.run(
        [
            uv.find_uv_bin(), "pip", "install", "--dry-run",
            "--python-platform", python_platform,
            "--python-version", PYTHON_VERSION,
            "--only-binary", ":all:",
            "--target", str(tmp_path / "target"),
            "-r", str(lock_file(deep_learning=deep_learning)),
        ],
        env={**os.environ, **extra_env},
        capture_output=True,
        text=True,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr


def _names(requirements: tuple[str, ...]) -> set[str]:
    """The packages of *requirements* that this platform gets."""
    parsed = [Requirement(spec) for spec in requirements]
    return {canonicalize_name(r.name) for r in parsed if r.marker is None or r.marker.evaluate()}


async def test_the_base_environment_is_created_and_works(tmp_path: Path) -> None:
    env = create_desktop_python_env(deep_learning=False, root=tmp_path / "env")

    await env.ensure()

    assert await env.is_ready()
    assert _names(BASE_REQUIREMENTS) <= await env.installed_packages()
    result = subprocess.run(
        [str(env.python_executable), "-c", SMOKE_TEST],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "ok", result.stderr


@pytest.mark.skipif(
    not os.environ.get("OPENDATASCI_TEST_DEEP_LEARNING"),
    reason="downloads several GB; set OPENDATASCI_TEST_DEEP_LEARNING=1",
)
async def test_the_deep_learning_environment_is_created_and_works(tmp_path: Path) -> None:
    env = create_desktop_python_env(deep_learning=True, root=tmp_path / "env")

    await env.ensure()

    assert (
        _names((*BASE_REQUIREMENTS, *DEEP_LEARNING_REQUIREMENTS)) <= await env.installed_packages()
    )
    code = "import torch, jax, flax, optax, transformers, sentence_transformers"
    if "falcata" in _names(DEEP_LEARNING_REQUIREMENTS):
        code += ", falcata"
    code += "; print('ok')"
    result = subprocess.run(
        [str(env.python_executable), "-c", code], capture_output=True, text=True
    )
    assert result.stdout.strip() == "ok", result.stderr
