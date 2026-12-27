"""Component test: the GPU and NPU rules added to the real macOS sandbox profile."""

import shlex
import sys
from pathlib import Path

import pytest

from opendatasci.entities.operating_systems import OperatingSystem
from opendatasci.sandbox import desktop

if sys.platform == "win32":
    pytest.skip("no sandbox on Windows", allow_module_level=True)

from sandbox_runtime.macos_sandbox import MacOSSandboxParams, wrap_command_macos


def test_only_the_accelerator_rules_are_added_to_the_profile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(desktop, "_ACCELERATOR_WARNING_EMITTED", False)
    # Quotes and spaces in the path must survive both the shell and the profile.
    temp_dir = tmp_path / "it's a \"temp\" dir"
    # The command holds the marker too: only the profile may change.
    command = f"echo '{desktop._PROFILE_MARKER}'"
    wrapped = wrap_command_macos(
        MacOSSandboxParams(command=command, needs_network_restriction=True)
    )
    with pytest.warns(RuntimeWarning, match="the Mac's GPU and Neural Engine"):
        exposed = desktop._expose_accelerators(wrapped, OperatingSystem.MACOS, temp_dir)

    before, after = shlex.split(wrapped), shlex.split(exposed)
    profile = before.index("-p") + 1
    added = set(after[profile].splitlines()) - set(before[profile].splitlines())
    escaped = str(temp_dir.resolve()).replace('"', '\\"')
    assert added == {
        '(allow iokit-open (iokit-user-client-class "AGXDeviceUserClient"))',
        '(allow mach-lookup (global-name "com.apple.MTLCompilerService"))',
        '(allow iokit-open (iokit-user-client-class "H11ANEInDirectPathClient"))',
        '(allow iokit-open (iokit-user-client-class "H1xANELoadBalancerDirectPathClient"))',
        '(allow mach-lookup (global-name "com.apple.appleneuralengine"))',
        '(allow file-issue-extension (require-all (extension-class "com.apple.app-sandbox.read") '
        f'(subpath "{escaped}")))',
    }
    del before[profile], after[profile]
    assert after == before
