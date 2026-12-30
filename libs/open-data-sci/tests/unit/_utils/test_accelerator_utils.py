"""Unit tests for ``opendatasci._utils.accelerator_utils``."""

import fnmatch
from collections.abc import Iterator

import pytest

from opendatasci._utils import accelerator_utils
from opendatasci._utils.accelerator_utils import discover_accelerator_devices


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    discover_accelerator_devices.cache_clear()
    yield
    discover_accelerator_devices.cache_clear()


def test_finds_compute_devices_but_never_display_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    compute = ["/dev/dri/renderD128", "/dev/nvidia-uvm", "/dev/nvidia0", "/dev/nvidiactl"]
    present = [*compute, "/dev/dri/card1", "/dev/nvidia-modeset", "/dev/sda"]
    monkeypatch.setattr(
        accelerator_utils.glob, "glob", lambda pattern: fnmatch.filter(present, pattern)
    )
    assert discover_accelerator_devices() == compute
