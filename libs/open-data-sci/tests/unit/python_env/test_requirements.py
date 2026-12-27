"""Unit tests for opendatasci.python_env.requirements — the trusted-package gate."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from opendatasci.python_env.requirements import (
    BASE_REQUIREMENTS,
    DEEP_LEARNING_PACKAGES,
    DEEP_LEARNING_REQUIREMENTS,
    TRUSTED_PACKAGES,
    UntrustedRequirementError,
    lock_file,
    trusted_packages,
    validate_requirements,
)


class TestValidateRequirements:
    def test_accepts_trusted_name(self) -> None:
        assert validate_requirements(["mlflow"]) == ["mlflow"]

    def test_accepts_version_specifier_and_extras(self) -> None:
        specs = ["mlflow>=3,<4", "pandas[excel]"]
        assert validate_requirements(specs) == specs

    def test_normalises_name_before_checking(self) -> None:
        assert validate_requirements(["Scikit_Learn"]) == ["Scikit_Learn"]

    def test_rejects_untrusted_name(self) -> None:
        with pytest.raises(UntrustedRequirementError, match="not-a-trusted-pkg"):
            validate_requirements(["mlflow", "not-a-trusted-pkg"])

    def test_names_every_untrusted_package_in_the_error(self) -> None:
        with pytest.raises(UntrustedRequirementError) as exc:
            validate_requirements(["evil-one", "evil-two"])
        assert "evil-one" in str(exc.value) and "evil-two" in str(exc.value)

    @pytest.mark.parametrize(
        "spec",
        [
            "mlflow @ https://example.com/mlflow.whl",
            "git+https://github.com/org/repo",
            "./local/path",
            "-r requirements.txt",
            "--index-url=https://evil.example mlflow",
            "mlflow; rm -rf /",
            "",
            "   ",
        ],
    )
    def test_rejects_non_name_specs(self, spec: str) -> None:
        with pytest.raises(UntrustedRequirementError):
            validate_requirements([spec])

    def test_rejects_empty_request(self) -> None:
        with pytest.raises(UntrustedRequirementError):
            validate_requirements([])

    def test_custom_trusted_set_is_injectable(self) -> None:
        assert validate_requirements(["foo"], trusted={"foo"}) == ["foo"]
        with pytest.raises(UntrustedRequirementError):
            validate_requirements(["mlflow"], trusted={"foo"})


class TestCuratedLists:
    def test_trusted_names_are_canonical(self) -> None:
        assert all(name == canonicalize_name(name) for name in TRUSTED_PACKAGES)

    def test_every_default_requirement_is_trusted(self) -> None:
        for spec in (*BASE_REQUIREMENTS, *DEEP_LEARNING_REQUIREMENTS):
            assert canonicalize_name(Requirement(spec).name) in TRUSTED_PACKAGES

    def test_mlflow_is_trusted_but_not_in_the_base_environment(self) -> None:
        assert "mlflow" in TRUSTED_PACKAGES
        assert all(Requirement(s).name != "mlflow" for s in BASE_REQUIREMENTS)


class TestTrustedPackages:
    @pytest.mark.parametrize(
        "name",
        ["boto3", "sagemaker", "sqlalchemy", "psycopg", "snowflake-connector-python", "interpret"],
    )
    def test_cloud_database_and_explainability_libraries_are_trusted(self, name: str) -> None:
        assert name in trusted_packages(deep_learning=False)

    @pytest.mark.parametrize("name", ["flaml", "mljar-supervised", "statsforecast"])
    def test_automl_libraries_are_trusted(self, name: str) -> None:
        assert name in trusted_packages(deep_learning=False)

    def test_falcata_is_a_regular_on_demand_package(self) -> None:
        assert "falcata" in trusted_packages(deep_learning=False)
        assert "falcata" not in DEEP_LEARNING_PACKAGES

    def test_deep_learning_frameworks_need_the_extra(self) -> None:
        assert "torch" in trusted_packages(deep_learning=True)
        assert "torch" not in trusted_packages(deep_learning=False)
        with pytest.raises(UntrustedRequirementError):
            validate_requirements(["torch"], trusted_packages(deep_learning=False))

    @pytest.mark.parametrize("name", ["onnxruntime", "onnx", "onnxscript", "openvino"])
    def test_npu_libraries_come_with_deep_learning_but_not_preinstalled(self, name: str) -> None:
        # The sandbox opens the NPU only when deep learning is on.
        assert name in trusted_packages(deep_learning=True)
        assert name not in trusted_packages(deep_learning=False)
        assert name not in DEEP_LEARNING_PACKAGES

    def test_everything_else_is_trusted_either_way(self) -> None:
        without = trusted_packages(deep_learning=False)
        assert {"mlflow", "scikit-learn", "lightgbm"} <= without
        assert without | trusted_packages(deep_learning=True) == TRUSTED_PACKAGES


def test_deep_learning_packages_are_canonical_names_of_the_deep_learning_requirements() -> None:
    assert DEEP_LEARNING_PACKAGES == {
        canonicalize_name(Requirement(spec).name) for spec in DEEP_LEARNING_REQUIREMENTS
    }


def _pins(path: Path) -> dict[str, str]:
    """``{name: version}`` of a ``uv pip compile`` output, markers ignored."""
    pins: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith(("#", " ")):
            continue
        requirement = Requirement(line)
        (specifier,) = requirement.specifier
        assert specifier.operator == "==", line
        pins[canonicalize_name(requirement.name)] = specifier.version
    return pins


def _names_of(requirements: tuple[str, ...]) -> set[str]:
    return {canonicalize_name(Requirement(spec).name) for spec in requirements}


class TestLockFiles:
    """The shipped lock files match the lists above; ``make pyenv-lock`` regenerates them."""

    def test_the_base_lock_pins_the_base_requirements_only(self) -> None:
        pins = _pins(lock_file(deep_learning=False))
        assert _names_of(BASE_REQUIREMENTS) <= pins.keys()
        assert not _names_of(DEEP_LEARNING_REQUIREMENTS) & pins.keys()

    def test_the_deep_learning_lock_pins_both(self) -> None:
        pins = _pins(lock_file(deep_learning=True))
        assert _names_of((*BASE_REQUIREMENTS, *DEEP_LEARNING_REQUIREMENTS)) <= pins.keys()

    def test_jax_gets_cuda_on_linux_only(self) -> None:
        lines = lock_file(deep_learning=True).read_text().splitlines()
        cuda = [line for line in lines if line.startswith(("jax-cuda", "nvidia-"))]
        assert any(line.startswith("jax-cuda13-plugin==") for line in cuda)
        assert all("sys_platform == 'linux'" in line for line in cuda)

    def test_both_locks_pin_the_base_requirements_alike(self) -> None:
        base, deep = _pins(lock_file(deep_learning=False)), _pins(lock_file(deep_learning=True))
        for name in _names_of(BASE_REQUIREMENTS):
            assert base[name] == deep[name], name

    def test_no_requirement_needs_a_source_build(self) -> None:
        # odfpy (pandas[excel]) only ships an sdist, and the environment installs wheels only.
        assert "odfpy" not in _pins(lock_file(deep_learning=True))
