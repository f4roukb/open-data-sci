"""Integration tests: the real SRT sandbox (needs bubblewrap, socat and ripgrep, or macOS).

Skipped when the sandbox can't run here, including when the unit or component
suites' stub of ``sandbox_runtime`` is loaded (``make test-integration`` runs
this folder on its own).
"""

import sys
from pathlib import Path

import pytest

from opendatasci.sandbox.srt import SRTSandboxFactory, check_sandbox_dependencies


def _srt_available() -> bool:
    if getattr(sys.modules.get("sandbox_runtime"), "__file__", None) is None:
        return False  # a test stub, not the real runtime
    try:
        check_sandbox_dependencies()
    except RuntimeError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _srt_available(), reason="SRT sandbox dependencies missing")


async def test_sandboxed_code_cannot_write_internal_state(tmp_path: Path) -> None:
    (tmp_path / ".opendatasci" / "agents").mkdir(parents=True)
    async with SRTSandboxFactory().create(workspace=str(tmp_path)) as sandbox:
        denied = await sandbox.execute("open('.opendatasci/agents/inbox', 'w').write('fake')")
        allowed = await sandbox.execute(
            "artifacts_directory.mkdir(exist_ok=True)\n"
            "(artifacts_directory / 'out.txt').write_text('ok')"
        )
    assert not denied.success
    assert not (tmp_path / ".opendatasci" / "agents" / "inbox").exists()
    assert allowed.success
    assert (tmp_path / "artifacts" / "out.txt").read_text() == "ok"


async def test_sandboxed_code_cannot_touch_agent_messaging(tmp_path: Path) -> None:
    from opendatasci.communication.desktop import agent_messaging_dir

    secret = agent_messaging_dir() / "other" / "inbox" / "1-m.json"
    secret.parent.mkdir(parents=True)
    secret.write_text('{"content": "private"}')
    async with SRTSandboxFactory().create(workspace=str(tmp_path)) as sandbox:
        read = await sandbox.execute(f"print(open({str(secret)!r}).read())")
        write = await sandbox.execute(
            f"open({str(secret.parent / '2-fake.json')!r}, 'w').write('fake')"
        )
    assert not read.success
    assert not write.success
    assert not (secret.parent / "2-fake.json").exists()
