"""Unit tests for ``opendatasci._utils.system_dependency_utils``."""

from pathlib import Path
from unittest.mock import patch

from opendatasci._utils.system_dependency_utils import (
    build_linux_install_command,
    running_package_managers,
)


def _process(proc: Path, pid: str, name: str) -> None:
    (proc / pid).mkdir()
    (proc / pid / "comm").write_text(f"{name}\n")


class TestRunningPackageManagers:
    def test_finds_the_package_managers_that_are_running(self, tmp_path: Path) -> None:
        # The kernel cuts process names at 15 characters: "unattended-upgrade" shows so.
        _process(tmp_path, "360012", "unattended-upgr")
        _process(tmp_path, "2001", "dnf")
        _process(tmp_path, "77", "bash")
        assert running_package_managers(tmp_path) == [(2001, "dnf"), (360012, "unattended-upgr")]

    def test_none_running(self, tmp_path: Path) -> None:
        _process(tmp_path, "77", "bash")
        (tmp_path / "self").mkdir()  # not a process id
        assert running_package_managers(tmp_path) == []

    def test_a_process_that_exits_while_listed_is_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "42").mkdir()  # its comm is already gone
        _process(tmp_path, "43", "apt-get")
        assert running_package_managers(tmp_path) == [(43, "apt-get")]

    def test_without_a_proc_filesystem(self, tmp_path: Path) -> None:
        # macOS and Windows have none: nothing is reported, nothing raises.
        assert running_package_managers(tmp_path / "missing") == []


class TestBuildLinuxInstallCommand:
    def test_apt_waits_for_a_package_manager_that_is_already_running(self) -> None:
        with patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"):
            argv = build_linux_install_command(["socat"])
        assert argv is not None
        assert argv[:2] == ["sudo", "apt-get"]
        assert "DPkg::Lock::Timeout=600" in argv
        assert argv[-3:] == ["install", "-y", "socat"]
