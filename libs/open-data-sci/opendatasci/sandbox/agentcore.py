"""Sandbox backed by an Amazon Bedrock AgentCore Code Interpreter session.

Python snippets run through the same ``sandbox/_runner.py`` as
:class:`~opendatasci.sandbox.srt.SRTSandbox` (fresh subprocess per call, JSON
payload after :data:`~opendatasci.sandbox.base.PAYLOAD_SENTINEL`), so results
match the local sandbox.

Workspace: when ``workspace_uri`` (``s3://bucket/prefix/``) is given, the
prefix is copied into the session's workspace directory before the first
execution and new/changed files are copied back after every execution. The
copy runs *inside* the interpreter with its own ``boto3``, so the code
interpreter must be a **custom** one (not ``aws.codeinterpreter.v1``) whose
execution role allows ``s3:ListBucket`` on the bucket (for the prefix) and
``s3:GetObject``/``s3:PutObject`` on ``prefix/*``, with network access to S3.

Limitations:
    * The whole prefix is downloaded on first use: unsuitable for very large
      datasets.
    * Deletions are not propagated back to S3; ``.opendatasci/`` is never
      synced in either direction.
    * Code is passed to the runner via an environment variable, capping a
      single snippet at roughly 96 KB (Linux's 128 KB per-string limit).
    * ``on_stdout_line`` is called after the run completes, not live.
"""

import asyncio
import base64
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from opendatasci.sandbox.base import (
    BaseSandbox,
    BaseSandboxFactory,
    SandboxExecResult,
    parse_runner_payload,
    validate_cli_command,
)

_RUNNER_SRC = Path(__file__).parent / "_runner.py"

# Paths inside the remote interpreter session.
_SESSION_DIR = "/tmp/opendatasci"

_SETUP_SNIPPET = """\
import base64, os
os.makedirs({workspace!r}, exist_ok=True)
with open({runner!r}, "wb") as f:
    f.write(base64.b64decode({runner_b64!r}))
"""

_RUN_SNIPPET = """\
import os, subprocess, sys
_ods = subprocess.run(
    [sys.executable, {runner!r}],
    cwd={workspace!r},
    env={{**os.environ, "OPENDATASCI_CODE_B64": {code_b64!r}, "OPENDATASCI_WORKSPACE": {workspace!r}}},
    capture_output=True,
    text=True,
)
print(_ods.stdout + _ods.stderr)
"""

_SYNC_SNIPPET = """\
import json, os, boto3
bucket, prefix, root, state, mode = {args!r}
s3 = boto3.client("s3")
seen = json.load(open(state)) if os.path.exists(state) else {{}}

def sig(path):
    st = os.stat(path)
    return [st.st_mtime_ns, st.st_size]

if mode == "pull":
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):]
            if not rel or rel.endswith("/") or rel.split("/")[0] == ".opendatasci":
                continue
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            s3.download_file(bucket, obj["Key"], path)
            seen[rel] = sig(path)
else:
    for d, dirs, files in os.walk(root):
        if d == root:
            dirs[:] = [x for x in dirs if x != ".opendatasci"]
        for name in files:
            path = os.path.join(d, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if seen.get(rel) != sig(path):
                s3.upload_file(path, bucket, prefix + rel)
                seen[rel] = sig(path)
with open(state, "w") as f:
    json.dump(seen, f)
"""


def _sync_snippet(mode: str, bucket: str, prefix: str, root: str, state: str) -> str:
    """Python source that pulls (``mode="pull"``) or pushes (``"push"``) the workspace."""
    return _SYNC_SNIPPET.format(args=(bucket, prefix, root, state, mode))


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"workspace_uri must be an s3:// URI, got {uri!r}")
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    if not bucket:
        raise ValueError(f"workspace_uri has no bucket: {uri!r}")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return bucket, prefix


class AgentCoreSandbox(BaseSandbox):
    """Sandbox running code in one AgentCore Code Interpreter session.

    Call :meth:`start` before use and :meth:`close` after (or acquire it via
    :class:`AgentCoreSandboxFactory`). See the module docstring for workspace
    sync semantics, IAM requirements and limitations.
    """

    def __init__(
        self,
        *,
        region_name: str | None = None,
        code_interpreter_identifier: str = "aws.codeinterpreter.v1",
        session_timeout_seconds: int | None = None,
        client: Any | None = None,
        workspace_uri: str | None = None,
    ) -> None:
        if client is None:
            import boto3

            client = boto3.client("bedrock-agentcore", region_name=region_name)
        self._client = client
        self._identifier = code_interpreter_identifier
        self._session_timeout = session_timeout_seconds
        self._s3 = _parse_s3_uri(workspace_uri) if workspace_uri else None

        self._workspace = f"{_SESSION_DIR}/workspace"
        self._runner = f"{_SESSION_DIR}/runner.py"
        self._sync_state = f"{_SESSION_DIR}/sync.json"

        self._session_id: str | None = None
        self._initialized = False
        self._lock = asyncio.Lock()
        self._history: list[SandboxExecResult] = []

    async def start(self) -> None:
        """Start the interpreter session."""
        kwargs: dict[str, Any] = {"codeInterpreterIdentifier": self._identifier}
        if self._session_timeout is not None:
            kwargs["sessionTimeoutSeconds"] = self._session_timeout
        response = await asyncio.to_thread(self._client.start_code_interpreter_session, **kwargs)
        self._session_id = response["sessionId"]

    async def close(self) -> None:
        """Stop the interpreter session (files not yet pushed are lost)."""
        if self._session_id is None:
            return
        session_id, self._session_id = self._session_id, None
        await asyncio.to_thread(
            self._client.stop_code_interpreter_session,
            codeInterpreterIdentifier=self._identifier,
            sessionId=session_id,
        )

    async def execute(
        self,
        code: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxExecResult:
        try:
            await self._ensure_initialized()
            code_b64 = base64.b64encode(code.encode("utf-8")).decode("ascii")
            raw = await self._python(
                _RUN_SNIPPET.format(
                    runner=self._runner, workspace=self._workspace, code_b64=code_b64
                )
            )
            await self._sync("push")
            payload = parse_runner_payload(raw)
            stdout = payload.get("stdout", "")
            if on_stdout_line is not None:
                for line in stdout.splitlines():
                    await on_stdout_line(line)
            if payload.get("success"):
                result = SandboxExecResult(
                    success=True, output=payload.get("result"), stdout=stdout, code=code
                )
            else:
                result = SandboxExecResult(
                    success=False,
                    error=payload.get("error", "Unknown execution error"),
                    stdout=stdout,
                    code=code,
                )
        except Exception as exc:
            result = self._fail(code, f"AgentCoreError: {exc}\n{traceback.format_exc()}")
        self._history.append(result)
        return result

    async def execute_cli(self, command: str) -> SandboxExecResult:
        error = validate_cli_command(command)
        if error:
            result = self._fail(command, f"Error: {error}")
            self._history.append(result)
            return result

        try:
            await self._ensure_initialized()
            text, structured, _ = await self._invoke(
                "executeCommand", {"command": f"cd {self._workspace} && {command}"}
            )
            await self._sync("push")
            exit_code = structured.get("exitCode", 0)
            combined = "\n".join(
                filter(None, [structured.get("stdout", text), structured.get("stderr", "")])
            )
            success = exit_code == 0
            result = SandboxExecResult(
                success=success,
                stdout=combined,
                error=None if success else f"Command failed (exit {exit_code})",
                code=command,
            )
        except Exception as exc:
            result = self._fail(command, f"AgentCoreCLIError: {exc}")
        self._history.append(result)
        return result

    def get_history(self) -> list[SandboxExecResult]:
        return list(self._history)

    def reset(self) -> None:
        """Clear the execution history; every ``execute()`` already starts fresh."""
        self._history.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _ensure_initialized(self) -> None:
        """Upload the runner and pull the workspace, once per session."""
        if self._initialized:
            return
        async with self._lock:
            if self._initialized:
                return
            runner_b64 = base64.b64encode(_RUNNER_SRC.read_bytes()).decode("ascii")
            await self._python(
                _SETUP_SNIPPET.format(
                    workspace=self._workspace, runner=self._runner, runner_b64=runner_b64
                )
            )
            await self._sync("pull")
            self._initialized = True

    async def _sync(self, mode: str) -> None:
        if self._s3 is not None:
            bucket, prefix = self._s3
            await self._python(
                _sync_snippet(mode, bucket, prefix, self._workspace, self._sync_state)
            )

    async def _python(self, code: str) -> str:
        """Run *code* in the interpreter and return its output; raise on error."""
        text, structured, is_error = await self._invoke(
            "executeCode", {"code": code, "language": "python"}
        )
        output = str(structured.get("stdout") or text)
        if is_error:
            raise RuntimeError(f"{output}\n{structured.get('stderr', '')}".strip())
        return output

    async def _invoke(
        self, tool: str, arguments: dict[str, Any]
    ) -> tuple[str, dict[str, Any], bool]:
        """Call ``InvokeCodeInterpreter`` and drain its event stream.

        Returns the concatenated text content, the last ``structuredContent``
        and whether any result was flagged ``isError``.
        """
        if self._session_id is None:
            raise RuntimeError("AgentCore session not started")

        def call() -> tuple[str, dict[str, Any], bool]:
            response = self._client.invoke_code_interpreter(
                codeInterpreterIdentifier=self._identifier,
                sessionId=self._session_id,
                name=tool,
                arguments=arguments,
            )
            texts: list[str] = []
            structured: dict[str, Any] = {}
            is_error = False
            for event in response["stream"]:
                if "result" not in event:
                    raise RuntimeError(f"AgentCore stream error: {event}")
                result = event["result"]
                texts.extend(b.get("text", "") for b in result.get("content", []))
                structured = result.get("structuredContent") or structured
                is_error = is_error or bool(result.get("isError"))
            return "".join(texts), structured, is_error

        return await asyncio.to_thread(call)

    def _fail(self, code: str, error: str) -> SandboxExecResult:
        return SandboxExecResult(success=False, error=error, stdout="", code=code)


class AgentCoreSandboxFactory(BaseSandboxFactory):
    """Factory yielding :class:`AgentCoreSandbox` instances, one session each.

    Usage::

        factory = AgentCoreSandboxFactory(
            region_name="us-east-1",
            code_interpreter_identifier="my-custom-interpreter-id",
        )
        async with factory.create(workspace="s3://bucket/tenant/workspace/") as sandbox:
            result = await sandbox.execute(code)
        # session stopped here

    Arguments are forwarded to :class:`AgentCoreSandbox`. The workspace is
    given per :meth:`create` call, so one factory serves many tenants: an
    ``s3://`` URI (``S3Workspace.get_reference()``) is synced into the session;
    a local path is refused, as the session cannot see the local filesystem.
    """

    def __init__(
        self,
        *,
        region_name: str | None = None,
        code_interpreter_identifier: str = "aws.codeinterpreter.v1",
        session_timeout_seconds: int | None = None,
        client: Any | None = None,
    ) -> None:
        self._kwargs: dict[str, Any] = {
            "region_name": region_name,
            "code_interpreter_identifier": code_interpreter_identifier,
            "session_timeout_seconds": session_timeout_seconds,
            "client": client,
        }

    @asynccontextmanager
    async def create(self, workspace: str | None = None) -> AsyncIterator[AgentCoreSandbox]:
        sandbox = AgentCoreSandbox(**self._kwargs, workspace_uri=workspace)
        await sandbox.start()
        try:
            yield sandbox
        finally:
            await sandbox.close()
