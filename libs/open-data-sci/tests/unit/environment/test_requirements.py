"""Unit tests for opendatasci.environment.requirements — the trusted-package gate."""

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from opendatasci.environment.requirements import (
    BASE_REQUIREMENTS,
    DEEP_LEARNING_REQUIREMENTS,
    TRUSTED_PACKAGES,
    UntrustedRequirementError,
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
    def test_deep_learning_frameworks_need_the_extra(self) -> None:
        assert "torch" in trusted_packages(deep_learning=True)
        assert "torch" not in trusted_packages(deep_learning=False)
        with pytest.raises(UntrustedRequirementError):
            validate_requirements(["torch"], trusted_packages(deep_learning=False))

    def test_everything_else_is_trusted_either_way(self) -> None:
        without = trusted_packages(deep_learning=False)
        assert {"mlflow", "scikit-learn", "lightgbm"} <= without
        assert without | trusted_packages(deep_learning=True) == TRUSTED_PACKAGES
