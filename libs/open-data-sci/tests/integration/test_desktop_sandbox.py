"""Integration tests: the real SRT sandbox (needs bubblewrap, socat and ripgrep, or macOS).

Skipped when the sandbox can't run here, including when the unit or component
suites' stub of ``sandbox_runtime`` is loaded (``make test-integration`` runs
this folder on its own).
"""

import sys
from pathlib import Path

import pytest

from opendatasci.sandbox.desktop_ipython_sandbox import DesktopIPythonSandbox
from opendatasci.sandbox.desktop_sandbox import DesktopSandboxFactory, check_sandbox_dependencies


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
    async with DesktopSandboxFactory().create(workspace=str(tmp_path)) as sandbox:
        denied = await sandbox.execute_python(
            "open('.opendatasci/agents/inbox', 'w').write('fake')"
        )
        allowed = await sandbox.execute_python(
            "artifacts_directory.mkdir(parents=True, exist_ok=True)\n"
            "(artifacts_directory / 'out.txt').write_text('ok')"
        )
    assert not denied.success
    assert not (tmp_path / ".opendatasci" / "agents" / "inbox").exists()
    assert allowed.success
    assert (tmp_path / "opendatasci" / "artifacts" / "out.txt").read_text() == "ok"


async def test_sandboxed_code_cannot_touch_agent_messaging(tmp_path: Path) -> None:
    from opendatasci.communication.desktop import agent_messaging_dir

    secret = agent_messaging_dir() / "other" / "inbox" / "1-m.json"
    secret.parent.mkdir(parents=True)
    secret.write_text('{"content": "private"}')
    async with DesktopSandboxFactory().create(workspace=str(tmp_path)) as sandbox:
        read = await sandbox.execute_python(f"print(open({str(secret)!r}).read())")
        write = await sandbox.execute_python(
            f"open({str(secret.parent / '2-fake.json')!r}, 'w').write('fake')"
        )
    assert not read.success
    assert not write.success
    assert not (secret.parent / "2-fake.json").exists()


async def test_commands_run_python_from_its_environment(tmp_path: Path) -> None:
    async with DesktopSandboxFactory().create(workspace=str(tmp_path)) as sandbox:
        result = await sandbox.execute_command(
            "python3 -c 'import sys; print(sys.prefix); print(1 > 0)' && ls"
        )
    assert result.success, result.stdout
    assert result.stdout.splitlines()[:2] == [sys.prefix, "True"]


async def test_commands_cannot_write_internal_state_either(tmp_path: Path) -> None:
    (tmp_path / ".opendatasci").mkdir()
    async with DesktopSandboxFactory().create(workspace=str(tmp_path)) as sandbox:
        denied = await sandbox.execute_command("echo fake > .opendatasci/inbox")
        allowed = await sandbox.execute_command(
            "mkdir -p opendatasci/artifacts && echo ok > opendatasci/artifacts/out.txt"
        )
    assert not denied.success
    assert not (tmp_path / ".opendatasci" / "inbox").exists()
    assert allowed.success
    assert (tmp_path / "opendatasci" / "artifacts" / "out.txt").read_text() == "ok\n"


async def test_the_ipython_kernel_keeps_state_inside_the_sandbox(tmp_path: Path) -> None:
    (tmp_path / ".opendatasci").mkdir()
    sandbox = DesktopIPythonSandbox(workspace_path=tmp_path, timeout=60)
    try:
        await sandbox.execute_python("rows = [1, 2, 3]")
        kept = await sandbox.execute_python("sum(rows)")
        denied = await sandbox.execute_python("open('.opendatasci/inbox', 'w').write('fake')")
        offline = await sandbox.execute_python(
            "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)"
        )
    finally:
        await sandbox.close()
    assert kept.outputs[-1]["data"]["text/plain"] == "6"
    assert denied.outputs[-1]["output_type"] == "error"
    assert not (tmp_path / ".opendatasci" / "inbox").exists()
    assert offline.outputs[-1]["output_type"] == "error"


async def test_notebooks_run_their_cells_in_the_sandbox(tmp_path: Path) -> None:
    import nbformat

    from opendatasci.notebooks.desktop import DesktopIPythonNotebookManager

    async with DesktopIPythonNotebookManager(tmp_path) as notebooks:
        load = await notebooks.edit_cell("sales", "rows = [1, 2, 3]")
        total = await notebooks.edit_cell("sales", "print(sum(rows))")
        await notebooks.run_cell("sales", load)
        cell = await notebooks.run_cell("sales", total)
    assert cell.outputs == [{"output_type": "stream", "name": "stdout", "text": "6\n"}]
    saved = nbformat.read(tmp_path / "opendatasci" / "notebooks" / "sales.ipynb", as_version=4)
    nbformat.validate(saved)
    assert [c.execution_count for c in saved.cells] == [1, 2]
