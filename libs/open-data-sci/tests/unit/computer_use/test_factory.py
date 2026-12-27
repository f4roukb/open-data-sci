"""Unit tests for opendatasci.computer_use.factory."""

from pathlib import Path

import pytest

from opendatasci.computer_use import (
    LinuxComputerUseManager,
    MacOSComputerUseManager,
    create_computer_use_manager,
)
from opendatasci.entities.operating_systems import OperatingSystem


@pytest.fixture
def _no_display(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)


@pytest.mark.usefixtures("_no_display")
class TestCreateComputerUseManager:
    def test_macos(self, tmp_path: Path) -> None:
        assert isinstance(
            create_computer_use_manager(tmp_path, OperatingSystem.MACOS), MacOSComputerUseManager
        )

    @pytest.mark.parametrize("variable", ["WAYLAND_DISPLAY", "DISPLAY"])
    def test_linux_with_a_display(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variable: str
    ) -> None:
        monkeypatch.setenv(variable, "wayland-0")
        assert isinstance(
            create_computer_use_manager(tmp_path, OperatingSystem.LINUX), LinuxComputerUseManager
        )

    def test_none_on_a_linux_server(self, tmp_path: Path) -> None:
        assert create_computer_use_manager(tmp_path, OperatingSystem.LINUX) is None

    @pytest.mark.parametrize("system", [OperatingSystem.WINDOWS, None])
    def test_none_elsewhere(self, tmp_path: Path, system: OperatingSystem | None) -> None:
        assert create_computer_use_manager(tmp_path, system) is None
