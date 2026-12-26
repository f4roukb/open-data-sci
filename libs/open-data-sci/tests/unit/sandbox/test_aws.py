"""Unit tests for the AgentCore Code Interpreter sandbox.

AgentCore is not supported by moto, so a fake ``bedrock-agentcore`` client
records calls and returns responses shaped like the botocore service model
(``InvokeCodeInterpreter`` returns ``{"stream": <iterable of {"result": ...}>}``).
"""

import base64
import contextlib
import io
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import pytest

from opendatasci.sandbox import aws as aws_sandbox
from opendatasci.sandbox.aws import AgentCoreSandbox, AgentCoreSandboxFactory
from opendatasci.sandbox.base import PAYLOAD_SENTINEL


def _kind(arguments: dict[str, Any]) -> str:
    if "command" in arguments:
        return "command"
    code = arguments["code"]
    if "OPENDATASCI_CODE_B64" in code:
        return "run"
    if "'pull', {" in code:
        return "pull"
    if "'push', {" in code:
        return "push"
    return "setup"


def _result(text: str = "", *, is_error: bool = False, **structured: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if structured:
        result["structuredContent"] = structured
    return {"sessionId": "sess1", "stream": iter([{"result": result}])}


def _payload(**fields: Any) -> str:
    return f"{PAYLOAD_SENTINEL}{json.dumps(fields)}"


class FakeClient:
    def __init__(self, responder: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None):
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._responder = responder or (lambda kind, kw: _result(_payload(success=True)))

    def start_code_interpreter_session(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("start", kwargs))
        return {
            "codeInterpreterIdentifier": kwargs["codeInterpreterIdentifier"],
            "sessionId": "sess1",
            "createdAt": "2026-01-01T00:00:00Z",
        }

    def stop_code_interpreter_session(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("stop", kwargs))
        return {}

    def invoke_code_interpreter(self, **kwargs: Any) -> dict[str, Any]:
        kind = _kind(kwargs["arguments"])
        self.calls.append((kind, kwargs))
        if kind in ("setup", "pull", "push"):
            return _result("")
        return self._responder(kind, kwargs)

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.calls]


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


async def test_create_starts_and_stops_session() -> None:
    client = FakeClient()
    factory = AgentCoreSandboxFactory(
        client=client, code_interpreter_identifier="my-ci", session_timeout_seconds=600
    )
    async with factory.create() as sandbox:
        assert isinstance(sandbox, AgentCoreSandbox)
        assert client.kinds() == ["start"]
    assert client.kinds() == ["start", "stop"]
    _, start = client.calls[0]
    assert start["codeInterpreterIdentifier"] == "my-ci"
    assert start["sessionTimeoutSeconds"] == 600
    _, stop = client.calls[1]
    assert stop == {"codeInterpreterIdentifier": "my-ci", "sessionId": "sess1"}


async def test_session_stopped_on_error() -> None:
    client = FakeClient()
    with pytest.raises(RuntimeError):
        async with AgentCoreSandboxFactory(client=client).create():
            raise RuntimeError("boom")
    assert client.kinds() == ["start", "stop"]


async def test_invocations_target_the_session() -> None:
    client = FakeClient()
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        await sandbox.execute_python("x = 1")
    for kind, kwargs in client.calls[1:-1]:
        assert kwargs["sessionId"] == "sess1"
        assert kwargs["codeInterpreterIdentifier"] == "aws.codeinterpreter.v1"
        assert kwargs["name"] == "executeCode"
        assert kwargs["arguments"]["language"] == "python"


# ---------------------------------------------------------------------------
# Python execution
# ---------------------------------------------------------------------------


async def test_execute_success_parses_runner_payload() -> None:
    client = FakeClient(
        lambda kind, kw: _result("hello\n" + _payload(success=True, stdout="hello\n", result="42"))
    )
    lines: list[str] = []

    async def on_line(line: str) -> None:
        lines.append(line)

    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_python("print('hello'); result = 42", on_stdout_line=on_line)

    assert result.success is True
    assert result.output == "42"
    assert result.stdout == "hello\n"
    assert result.code == "print('hello'); result = 42"
    assert lines == ["hello"]
    run = next(kw for kind, kw in client.calls if kind == "run")
    encoded = base64.b64encode(b"print('hello'); result = 42").decode()
    assert encoded in run["arguments"]["code"]


async def test_execute_error_payload() -> None:
    client = FakeClient(
        lambda kind, kw: _result(_payload(success=False, stdout="partial", error="ValueError: x"))
    )
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_python("raise ValueError('x')")
    assert result.success is False
    assert result.error == "ValueError: x"
    assert result.stdout == "partial"


async def test_execute_tool_error_is_reported() -> None:
    client = FakeClient(lambda kind, kw: _result("Traceback: kaput", is_error=True))
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_python("x = 1")
    assert result.success is False
    assert result.error is not None and "kaput" in result.error


async def test_execute_missing_payload_is_reported() -> None:
    client = FakeClient(lambda kind, kw: _result("no sentinel here"))
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_python("x = 1")
    assert result.success is False
    assert result.error is not None and "no payload sentinel" in result.error


async def test_setup_runs_once() -> None:
    client = FakeClient()
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        await sandbox.execute_python("a = 1")
        await sandbox.execute_python("b = 2")
    assert client.kinds() == ["start", "setup", "run", "run", "stop"]


async def test_run_snippet_executes_runner_in_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute the generated snippet locally, as the interpreter would."""
    monkeypatch.setattr(aws_sandbox, "_SESSION_DIR", str(tmp_path))

    def run_locally(kind: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(kwargs["arguments"]["code"], {})  # noqa: S102
        return _result(out.getvalue())

    client = FakeClient(run_locally)
    client.invoke_code_interpreter = _exec_setup_too(client, run_locally)  # type: ignore[method-assign]
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_python(
            "from pathlib import Path\nPath('out.txt').write_text('hi')\nprint('done')\nresult = 7"
        )
    assert result.success is True, result.error
    assert result.output == "7"
    assert result.stdout == "done\n"
    assert (tmp_path / "workspace" / "out.txt").read_text() == "hi"


def _exec_setup_too(
    client: FakeClient, run_locally: Callable[[str, dict[str, Any]], dict[str, Any]]
) -> Callable[..., dict[str, Any]]:
    def invoke(**kwargs: Any) -> dict[str, Any]:
        kind = _kind(kwargs["arguments"])
        client.calls.append((kind, kwargs))
        return run_locally(kind, kwargs)

    return invoke


# ---------------------------------------------------------------------------
# CLI execution
# ---------------------------------------------------------------------------


async def test_execute_command_runs_any_command() -> None:
    client = FakeClient(lambda kind, kw: _result("True\n", stdout="True\n", exitCode=0))
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_command("python3 -c 'import sys; print(1 > 0)'")
    assert result.success is True
    _, cmd = next(c for c in client.calls if c[0] == "command")
    assert cmd["arguments"]["command"].endswith("&& python3 -c 'import sys; print(1 > 0)'")


async def test_execute_command_reports_output_lines_after_the_run() -> None:
    client = FakeClient(lambda kind, kw: _result("", stdout="a\nb\n", exitCode=0))
    lines: list[str] = []

    async def on_line(line: str) -> None:
        lines.append(line)

    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        await sandbox.execute_command("ls", on_stdout_line=on_line)
    assert lines == ["a", "b"]


async def test_ports_cannot_be_exposed_from_agentcore() -> None:
    client = FakeClient()
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        assert not sandbox.can_expose_ports
        assert not sandbox.controls_network
        result = await sandbox.execute_command("streamlit run app.py", expose_port=8501)
    assert result.success is False
    assert "can't expose ports" in (result.error or "")
    assert not any(kind == "command" for kind, _ in client.calls)


async def test_runs_on_linux() -> None:
    async with AgentCoreSandboxFactory(client=FakeClient()).create() as sandbox:
        assert sandbox.platform == "Linux"


async def test_execute_command_runs_command_in_workspace() -> None:
    client = FakeClient(
        lambda kind, kw: _result("a.csv\n", stdout="a.csv\n", stderr="", exitCode=0)
    )
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_command("ls -la")
    assert result.success is True
    assert result.stdout == "a.csv\n"
    _, cmd = next(c for c in client.calls if c[0] == "command")
    assert cmd["name"] == "executeCommand"
    assert cmd["arguments"]["command"].endswith("&& ls -la")


async def test_execute_command_nonzero_exit() -> None:
    client = FakeClient(lambda kind, kw: _result("", stdout="", stderr="nope", exitCode=2))
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        result = await sandbox.execute_command("cat missing.txt")
    assert result.success is False
    assert result.error == "Command failed (exit 2)"
    assert result.stdout == "nope"


# ---------------------------------------------------------------------------
# Workspace sync
# ---------------------------------------------------------------------------


async def test_workspace_pulled_before_first_run_and_pushed_after_each() -> None:
    client = FakeClient(
        lambda kind, kw: (
            _result("", stdout="", stderr="", exitCode=0)
            if kind == "command"
            else _result(_payload(success=True))
        )
    )
    factory = AgentCoreSandboxFactory(client=client)
    async with factory.create(workspace="s3://bkt/tenant/ws/") as sandbox:
        await sandbox.execute_python("a = 1")
        await sandbox.execute_python("b = 2")
        await sandbox.execute_command("ls")
    assert client.kinds() == [
        "start",
        "setup",
        "pull",
        "run",
        "push",
        "run",
        "push",
        "command",
        "push",
        "stop",
    ]
    pull = next(kw for kind, kw in client.calls if kind == "pull")
    assert "'bkt'" in pull["arguments"]["code"]
    assert "'tenant/ws/'" in pull["arguments"]["code"]


async def test_no_sync_without_workspace_uri() -> None:
    client = FakeClient()
    async with AgentCoreSandboxFactory(client=client).create() as sandbox:
        await sandbox.execute_python("a = 1")
    assert "pull" not in client.kinds() and "push" not in client.kinds()


async def test_one_factory_serves_several_workspaces() -> None:
    client = FakeClient(
        lambda kind, kw: (
            _result("", stdout="", stderr="", exitCode=0)
            if kind == "command"
            else _result(_payload(success=True))
        )
    )
    factory = AgentCoreSandboxFactory(client=client)
    for uri in ("s3://bkt/tenant-a/ws/", "s3://bkt/tenant-b/ws/"):
        async with factory.create(workspace=uri) as sandbox:
            await sandbox.execute_python("a = 1")
    pulls = [kw["arguments"]["code"] for kind, kw in client.calls if kind == "pull"]
    assert "tenant-a/ws/" in pulls[0] and "tenant-b/ws/" in pulls[1]


async def test_factory_refuses_a_desktop_workspace() -> None:
    with pytest.raises(ValueError, match="s3://"):
        async with AgentCoreSandboxFactory(client=FakeClient()).create(workspace="/local/path"):
            pass


def test_invalid_workspace_uri_rejected() -> None:
    with pytest.raises(ValueError):
        AgentCoreSandbox(client=FakeClient(), workspace_uri="/local/path")


class _FakeS3:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects
        self.uploads: list[str] = []
        self.client_kwargs: dict[str, Any] = {}

    def with_client_kwargs(self, kwargs: dict[str, Any]) -> "_FakeS3":
        self.client_kwargs = kwargs
        return self

    def get_paginator(self, name: str) -> Any:
        assert name == "list_objects_v2"
        objects = self.objects

        class _P:
            def paginate(self, Bucket: str, Prefix: str) -> list[dict[str, Any]]:  # noqa: N803
                return [{"Contents": [{"Key": k} for k in objects if k.startswith(Prefix)]}]

        return _P()

    def download_file(self, bucket: str, key: str, path: str) -> None:
        Path(path).write_bytes(self.objects[key])

    def upload_file(self, path: str, bucket: str, key: str) -> None:
        self.uploads.append(key)
        self.objects[key] = Path(path).read_bytes()


@pytest.fixture
def fake_s3(monkeypatch: pytest.MonkeyPatch) -> _FakeS3:
    s3 = _FakeS3(
        {
            "t/ws/data.csv": b"a,b\n",
            "t/ws/sub/x.txt": b"x",
            "t/ws/.opendatasci/state.json": b"{}",
            "t/ws/sub/": b"",
        }
    )
    boto3 = ModuleType("boto3")
    boto3.client = lambda name, **kwargs: s3.with_client_kwargs(kwargs)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", boto3)
    return s3


def test_sync_snippet_pull_skips_opendatasci(tmp_path: Path, fake_s3: _FakeS3) -> None:
    root, state = tmp_path / "ws", str(tmp_path / "sync.json")
    root.mkdir()
    exec(aws_sandbox._sync_snippet("pull", "b", "t/ws/", str(root), state), {})  # noqa: S102
    assert (root / "data.csv").read_bytes() == b"a,b\n"
    assert (root / "sub" / "x.txt").read_bytes() == b"x"
    assert not (root / ".opendatasci").exists()


def test_sync_snippet_push_uploads_only_changed_and_skips_opendatasci(
    tmp_path: Path, fake_s3: _FakeS3
) -> None:
    root, state = tmp_path / "ws", str(tmp_path / "sync.json")
    root.mkdir()
    exec(aws_sandbox._sync_snippet("pull", "b", "t/ws/", str(root), state), {})  # noqa: S102
    (root / "new.txt").write_text("new")
    (root / ".opendatasci").mkdir()
    (root / ".opendatasci" / "secret.json").write_text("{}")
    exec(aws_sandbox._sync_snippet("push", "b", "t/ws/", str(root), state), {})  # noqa: S102
    assert fake_s3.uploads == ["t/ws/new.txt"]
    # Nothing changed since: a second push uploads nothing.
    exec(aws_sandbox._sync_snippet("push", "b", "t/ws/", str(root), state), {})  # noqa: S102
    assert fake_s3.uploads == ["t/ws/new.txt"]


def test_sync_snippet_uses_the_credentials_it_is_given(tmp_path: Path, fake_s3: _FakeS3) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    creds = {"aws_access_key_id": "AKIA1"}
    snippet = aws_sandbox._sync_snippet("pull", "b", "t/ws/", str(root), str(tmp_path / "s"), creds)
    exec(snippet, {})  # noqa: S102
    assert fake_s3.client_kwargs == creds


# ---------------------------------------------------------------------------
# Tenant credentials
# ---------------------------------------------------------------------------


class _Frozen:
    def __init__(self, n: int) -> None:
        self.access_key, self.secret_key, self.token = f"AKIA{n}", f"secret{n}", f"token{n}"


class FakeSession:
    """A boto3 session whose credentials change every time they are read, as on refresh."""

    region_name = "eu-west-1"

    def __init__(self) -> None:
        self.reads = 0

    def get_credentials(self) -> Any:
        session = self

        class _Credentials:
            def get_frozen_credentials(self) -> _Frozen:
                session.reads += 1
                return _Frozen(session.reads)

        return _Credentials()


def _ok(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    if kind == "command":
        return _result("", stdout="", stderr="", exitCode=0)
    return _result(_payload(success=True))


async def test_code_runs_with_the_sessions_credentials() -> None:
    client = FakeClient(_ok)
    factory = AgentCoreSandboxFactory(client=client, session=FakeSession())
    async with factory.create(workspace="s3://bkt/tenant/ws/") as sandbox:
        await sandbox.execute_python("a = 1")
        await sandbox.execute_command("ls")
    code = {kind: kw["arguments"] for kind, kw in client.calls if kind not in ("start", "stop")}
    for kind in ("pull", "run", "push"):
        assert "AKIA" in code[kind]["code"], kind
        assert "token" in code[kind]["code"], kind
    assert "export AWS_ACCESS_KEY_ID=AKIA" in code["command"]["command"]
    assert "AWS_DEFAULT_REGION" in code["run"]["code"]


async def test_credentials_are_read_again_for_every_call() -> None:
    # A long session never runs on credentials that have since expired.
    client = FakeClient(_ok)
    async with AgentCoreSandboxFactory(client=client, session=FakeSession()).create() as sandbox:
        await sandbox.execute_python("a = 1")
        await sandbox.execute_python("b = 2")
    runs = [kw["arguments"]["code"] for kind, kw in client.calls if kind == "run"]
    assert "'AKIA1'" in runs[0] and "'AKIA2'" in runs[1]


async def test_without_a_session_the_interpreters_own_role_is_used() -> None:
    client = FakeClient(_ok)
    async with AgentCoreSandboxFactory(client=client).create(workspace="s3://b/t/ws/") as sandbox:
        await sandbox.execute_python("a = 1")
    for kind, kw in client.calls:
        if kind not in ("start", "stop"):
            assert "AWS_ACCESS_KEY_ID" not in str(kw["arguments"])
            assert "aws_access_key_id" not in str(kw["arguments"])
