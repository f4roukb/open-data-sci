"""Component tests: the real SRT sandbox (needs bubblewrap, socat and ripgrep, or macOS).

Skipped when the sandbox can't run here, including when the unit suite's stub of
``sandbox_runtime`` is loaded (e.g. ``pytest tests`` runs both suites in one process).
"""

import asyncio
import contextlib
import http.server
import os
import signal
import socket
import sys
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from opendatasci._utils.accelerator_utils import discover_accelerator_devices
from opendatasci.configs import OpenDataSciConfig
from opendatasci.sandbox import desktop as desktop_module
from opendatasci.sandbox.desktop import (
    DesktopIPythonSandbox,
    DesktopSandboxFactory,
    check_sandbox_dependencies,
)


def _srt_available() -> bool:
    if getattr(sys.modules.get("sandbox_runtime"), "__file__", None) is None:
        return False  # a test stub, not the real runtime
    try:
        check_sandbox_dependencies(OpenDataSciConfig().operating_system)
    except RuntimeError:
        return False
    return True


pytestmark = [
    pytest.mark.skipif(
        not _srt_available(),
        reason="needs the real SRT sandbox and its system dependencies, not a stub",
    ),
    # One event loop for every test, as in the app: the runtime's proxies start
    # once per process, on the loop that is running then.
    pytest.mark.asyncio(loop_scope="module"),
]


@pytest.fixture(autouse=True)
def home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A home folder of the test's own, so the sandbox's cache and the secrets
    it hides are the test's, not the user's."""
    home = tmp_path_factory.mktemp("home")
    (home / ".opendatasci" / "secrets").mkdir(parents=True)
    (home / ".opendatasci" / "secrets" / "api.yaml").write_text("anthropic_api_key: sk-x\n")
    monkeypatch.setenv("HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def own_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    """An allowlist of the test's own, empty: what one test allows, the next doesn't."""
    monkeypatch.setattr(desktop_module, "_allowed_domains", [])


@pytest.fixture
def host_server() -> Iterator[int]:
    """An HTTP server on the host's localhost that answers "hello"."""

    class Hello(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


_GET = "python3 -c 'import urllib.request, sys; print(urllib.request.urlopen(sys.argv[1], timeout=10).read().decode())'"


async def test_sandboxed_code_cannot_write_internal_state(tmp_path: Path) -> None:
    (tmp_path / ".opendatasci" / "agents").mkdir(parents=True)
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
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


@pytest.mark.skipif(not discover_accelerator_devices(), reason="needs a GPU or NPU")
@pytest.mark.parametrize("gpu_access", [True, False])
async def test_the_gpu_is_visible_only_with_gpu_access(tmp_path: Path, gpu_access: bool) -> None:
    factory = DesktopSandboxFactory(
        gpu_access=gpu_access, operating_system=OpenDataSciConfig().operating_system
    )
    async with factory.create(workspace=str(tmp_path)) as sandbox:
        result = await sandbox.execute_command("ls " + " ".join(discover_accelerator_devices()))
        modeset = await sandbox.execute_command("ls /dev/nvidia-modeset")
    assert result.success is gpu_access
    assert not modeset.success


async def test_sandboxed_code_cannot_touch_agent_messaging(tmp_path: Path) -> None:
    from opendatasci.communication.desktop import agent_messaging_dir

    secret = agent_messaging_dir() / "other" / "inbox" / "1-m.json"
    secret.parent.mkdir(parents=True)
    secret.write_text('{"content": "private"}')
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        read = await sandbox.execute_python(f"print(open({str(secret)!r}).read())")
        write = await sandbox.execute_python(
            f"open({str(secret.parent / '2-fake.json')!r}, 'w').write('fake')"
        )
    assert not read.success
    assert not write.success
    assert not (secret.parent / "2-fake.json").exists()


async def test_sessions_cannot_read_each_others_temp_folder(tmp_path: Path) -> None:
    from opendatasci._utils.fs_utils import session_temp_dir

    def download(session_id: str) -> Path:
        file = session_temp_dir(f"{tmp_path.name}-{session_id}") / "tool_results" / "page.md"
        file.parent.mkdir(parents=True)
        file.write_text(session_id)
        return file

    own, other = download("own"), download("other")
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path), session_temp_dir=own.parent.parent
    ) as sandbox:
        later = download("later")  # a session started after this one
        read_own = await sandbox.execute_python(f"print(open({str(own)!r}).read())")
        write_own = await sandbox.execute_python(f"open({str(own)!r}, 'w').write('fake')")
        scratch = await sandbox.execute_python(
            "import tempfile; f = tempfile.NamedTemporaryFile(); f.write(b'x'); print('ok')"
        )
        listed = [
            await sandbox.execute_command(f"ls {file.parent.parent}") for file in (own, other)
        ]
        reads = [
            await sandbox.execute_python(f"print(open({str(file)!r}).read())")
            for file in (other, later)
        ]
        commands = [await sandbox.execute_command(f"cat {file}") for file in (other, later)]
    assert read_own.success and "own" in read_own.stdout
    assert not write_own.success
    assert own.read_text() == "own"
    assert scratch.success, scratch.stdout
    # Every session's folder is seen, but only its own is open.
    assert listed[0].stdout.split() == ["tool_results"]
    assert not listed[1].stdout.split()
    assert not any(result.success for result in [*reads, *commands])


async def test_commands_can_write_to_tmp_but_not_to_opendatascis_folder(tmp_path: Path) -> None:
    from opendatasci._utils.fs_utils import opendatasci_temp_dir, session_temp_dir

    session = session_temp_dir(f"{tmp_path.name}-own")
    saved = session / "state" / "conversation.json"
    saved.parent.mkdir()
    saved.write_text("true")
    ours, name = opendatasci_temp_dir(), tmp_path.name
    script = Path("/tmp") / f"{name}-script.py"
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path), session_temp_dir=session
    ) as sandbox:
        try:
            wrote = await sandbox.execute_command(
                f"echo 'print(6 * 7)' > {script} && python3 {script}"
            )
            assert script.read_text() == "print(6 * 7)\n"  # the user can open it too
        finally:
            script.unlink(missing_ok=True)
        denied = [
            await sandbox.execute_command(command)
            for command in (
                f"echo false > {saved}",
                f"rm -rf {session}",
                f"mkdir {session}/inbox",
                f"mkdir {ours}/sessions/{name}-made-up",
                f"mv {ours} {ours}-moved",
                f"mv {ours}/sessions {ours}/moved",
            )
        ]
    assert wrote.success and "42" in wrote.stdout
    assert not any(result.success for result in denied)
    assert saved.read_text() == "true"
    assert [path.name for path in session.iterdir()] == ["state"]
    assert not (ours / "sessions" / f"{name}-made-up").exists()


async def test_commands_run_python_from_its_environment(tmp_path: Path) -> None:
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        result = await sandbox.execute_command(
            "python3 -c 'import sys; print(sys.prefix); print(1 > 0)' && ls"
        )
    assert result.success, result.stdout
    assert result.stdout.splitlines()[:2] == [sys.prefix, "True"]


async def test_commands_cannot_write_internal_state_either(tmp_path: Path) -> None:
    (tmp_path / ".opendatasci").mkdir()
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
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
    sandbox = DesktopIPythonSandbox(
        workspace_path=tmp_path, timeout=60, operating_system=OpenDataSciConfig().operating_system
    )
    try:
        await sandbox.execute_python("rows = [1, 2, 3]")
        kept = await sandbox.execute_python("sum(rows)")
        denied = await sandbox.execute_python("open('.opendatasci/inbox', 'w').write('fake')")
        not_allowed = await sandbox.execute_python(
            "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)"
        )
    finally:
        await sandbox.close()
    assert kept.outputs[-1]["data"]["text/plain"] == "6"
    assert denied.outputs[-1]["output_type"] == "error"
    assert not (tmp_path / ".opendatasci" / "inbox").exists()
    assert not_allowed.outputs[-1]["output_type"] == "error"  # PyPI isn't an allowed domain


async def test_notebooks_run_their_cells_in_the_sandbox(tmp_path: Path) -> None:
    import nbformat

    from opendatasci.notebooks.desktop import DesktopIPythonNotebookManager

    async with DesktopIPythonNotebookManager(
        tmp_path, operating_system=OpenDataSciConfig().operating_system
    ) as notebooks:
        load = await notebooks.edit_cell("sales", "rows = [1, 2, 3]")
        total = await notebooks.edit_cell("sales", "print(sum(rows))")
        await notebooks.run_cell("sales", load)
        cell = await notebooks.run_cell("sales", total)
    assert cell.outputs == [{"output_type": "stream", "name": "stdout", "text": "6\n"}]
    saved = nbformat.read(tmp_path / "opendatasci" / "notebooks" / "sales.ipynb", as_version=4)
    nbformat.validate(saved)
    assert [c.execution_count for c in saved.cells] == [1, 2]


# ---------------------------------------------------------------------------
# What the agent needs: the network it's allowed, caches, git, temp files,
# servers the user can open — and still no secrets
# ---------------------------------------------------------------------------


async def test_a_host_not_allowed_is_blocked_and_reported(tmp_path: Path) -> None:
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        result = await sandbox.execute_command(f"{_GET} https://blocked.example.com/")
    assert not result.success
    assert result.blocked_domains == ["blocked.example.com"]


async def test_an_allowed_host_is_reachable(tmp_path: Path, host_server: int) -> None:
    # A host the test controls: the host's localhost, reached through the proxy
    # (the runtime sends localhost direct by default, inside the sandbox).
    get = f"NO_PROXY= no_proxy= {_GET} http://localhost:{host_server}/"
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        before = await sandbox.execute_command(get)
        await sandbox.allow_domains(["localhost"])
        after = await sandbox.execute_command(get)
    assert not before.success
    assert after.success, after.stdout
    assert after.stdout.strip() == "hello"
    assert after.blocked_domains == []


async def test_git_works_in_the_workspace_as_the_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity = AsyncMock(return_value={"name": "Ada Lovelace", "email": "ada@example.com"})
    monkeypatch.setattr(desktop_module, "_host_git_identity", identity)
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        result = await sandbox.execute_command(
            "git init -q && echo x > a.txt && git add a.txt && git commit -qm first "
            "&& git log --format='%an <%ae>'"
        )
    assert result.success, result.stdout
    assert result.stdout.strip() == "Ada Lovelace <ada@example.com>"


async def test_caches_outlive_the_session_and_secrets_stay_hidden(
    tmp_path: Path, home: Path
) -> None:
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as first:
        wrote = await first.execute_command('echo kept > "$XDG_CACHE_HOME/probe"')
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as second:
        read = await second.execute_command('cat "$XDG_CACHE_HOME/probe"')
        secrets = await second.execute_command(f"cat {home}/.opendatasci/secrets/api.yaml")
    assert wrote.success, wrote.stdout
    assert read.stdout.strip() == "kept"
    assert (home / ".opendatasci" / "cache" / "probe").read_text() == "kept\n"
    assert not secrets.success
    assert "sk-x" not in secrets.stdout


async def test_temporary_files_work(tmp_path: Path) -> None:
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        result = await sandbox.execute_python(
            "import tempfile\nwith tempfile.NamedTemporaryFile() as f:\n    f.write(b'x')"
        )
    assert result.success, result.error
    assert sorted(p.name for p in tmp_path.iterdir()) == [".opendatasci"]


async def test_a_served_port_is_reachable_from_the_host(tmp_path: Path) -> None:
    port = _free_port()
    (tmp_path / "index.html").write_text("served")
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        serving = asyncio.create_task(
            sandbox.execute_command(
                f"python3 -m http.server {port} --bind 127.0.0.1", expose_port=port
            )
        )
        try:
            body = await asyncio.to_thread(_get_when_up, f"http://127.0.0.1:{port}/index.html")
        finally:
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)
    assert body == "served"
    with socket.socket() as again:  # released once the command ends
        again.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # past TIME_WAIT
        again.bind(("127.0.0.1", port))
        again.listen()


def _get_when_up(url: str, attempts: int = 50) -> str:
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:  # noqa: S310
                return response.read().decode()
        except OSError:
            import time

            time.sleep(0.2)
    raise AssertionError(f"{url} never answered")


async def test_shell_commands_get_a_temp_folder_that_exists(tmp_path: Path) -> None:
    async with DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system).create(
        workspace=str(tmp_path)
    ) as sandbox:
        result = await sandbox.execute_command('mktemp && echo x > "$TMPDIR/file"')
    assert result.success, result.error


_USE_A_SANDBOX = """
import asyncio, signal, sys
from pathlib import Path
from opendatasci.configs import OpenDataSciConfig
from opendatasci.sandbox.desktop import DesktopSandboxFactory

async def main():
    factory = DesktopSandboxFactory(operating_system=OpenDataSciConfig().operating_system)
    async with factory.create(workspace=sys.argv[1]) as sandbox:
        assert (await sandbox.execute_command("true")).success
        me = Path("/proc/self/task")
        children = [t.joinpath("children").read_text() for t in me.iterdir()]
        print(*" ".join(children).split(), flush=True)
        if sys.argv[2] == "wait":
            await sandbox.execute_command("echo $$ > started; sleep 61.7")

# Python's default, which a test run started in a shell's background doesn't have.
signal.signal(signal.SIGINT, signal.default_int_handler)
asyncio.run(main())
"""


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has bridge processes")
@pytest.mark.parametrize(
    "stop", [None, signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGKILL]
)
async def test_a_script_leaves_no_process_behind_and_can_be_stopped(
    tmp_path: Path, stop: signal.Signals | None
) -> None:
    script = await asyncio.create_subprocess_exec(
        sys.executable, "-c", _USE_A_SANDBOX, str(tmp_path), "wait" if stop else "exit",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )  # fmt: skip
    assert script.stdout is not None
    children = (await script.stdout.readline()).split()
    assert len(children) >= 2  # the two bridge processes
    if stop is not None:
        while not (tmp_path / "started").exists():  # its command runs
            await asyncio.sleep(0.05)
        script.send_signal(stop)
    returncode = await asyncio.wait_for(script.wait(), timeout=20)
    assert (returncode == 0) is (stop is None)
    await asyncio.sleep(0.5)
    if stop is not signal.SIGKILL:  # which leaves no chance to stop them
        assert [pid for pid in children if Path(f"/proc/{pid.decode()}").exists()] == []
    else:
        for pid in children:
            os.kill(int(pid), signal.SIGTERM)
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        with contextlib.suppress(OSError):  # it ended meanwhile
            command = cmdline.read_bytes()
            assert not (str(tmp_path).encode() in command and b"sleep 61.7" in command)
