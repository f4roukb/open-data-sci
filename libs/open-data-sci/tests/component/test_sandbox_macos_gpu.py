"""Component test: the GPU rules added to the real macOS sandbox profile."""

import shlex
import sys
from unittest.mock import patch

import pytest

from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.sandbox import desktop

if sys.platform == "win32":
    pytest.skip("no sandbox on Windows", allow_module_level=True)

from sandbox_runtime.macos_sandbox import MacOSSandboxParams, wrap_command_macos


def test_only_the_two_metal_rules_are_added_to_the_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(desktop, "_ACCELERATOR_WARNING_EMITTED", False)
    # The command holds the marker too: only the profile may change.
    command = f"echo '{desktop._PROFILE_MARKER}'"
    wrapped = wrap_command_macos(
        MacOSSandboxParams(command=command, needs_network_restriction=True)
    )
    with (
        patch.object(OperatingSystem, "current", return_value=OperatingSystem.MACOS),
        pytest.warns(RuntimeWarning, match="the Mac's GPU"),
    ):
        exposed = desktop._expose_accelerators(wrapped)

    before, after = shlex.split(wrapped), shlex.split(exposed)
    profile = before.index("-p") + 1
    added = set(after[profile].splitlines()) - set(before[profile].splitlines())
    assert added == {
        '(allow iokit-open (iokit-user-client-class "AGXDeviceUserClient"))',
        '(allow mach-lookup (global-name "com.apple.MTLCompilerService"))',
    }
    del before[profile], after[profile]
    assert after == before
