"""Sandbox backed by an Amazon Bedrock AgentCore Code Interpreter session.

Python snippets run through the same ``sandbox/_runner.py`` as
:class:`~opendatasci.sandbox.desktop.DesktopSandbox` (fresh subprocess per call, JSON
payload after :data:`~opendatasci.sandbox.base.PAYLOAD_SENTINEL`), so results
match the desktop sandbox.

Workspace: when ``workspace_uri`` (``s3://bucket/prefix/``) is given, the
prefix is copied into the session's workspace directory before the first
execution and new/changed files are copied back after every execution. The
copy runs *inside* the interpreter with ``boto3``, so the code interpreter must
be a **custom** one (not ``aws.codeinterpreter.v1``) with network access to S3.

Permissions: the code that runs here is written by the model, so it can do
anything the credentials in the session allow, whatever prefix the agent was
given. Give the sandbox a ``session`` holding the tenant's credentials (see
:func:`~opendatasci.aws_credentials.assume_role_session`): the sync and every
execution then run as the tenant's role, with its credentials renewed before
each call. What needs setting up:

    * The tenant's role allows what the tenant may reach: at least
      ``s3:ListBucket`` on the bucket for its prefix and ``s3:GetObject`` /
      ``s3:PutObject`` on ``<prefix>*``, plus anything else that tenant may use.
      Its trust policy lets the service's role assume it.
    * The interpreter's execution role allows **nothing**. Code in the session
      can always reach that role's credentials, so any permission it holds is
      open to every tenant.
    * The service's role may ``sts:AssumeRole`` the tenants' roles.

Without a ``session``, the sync and the code use the interpreter's execution
role, which is then shared by every tenant: only for a single tenant.

Limitations:
    * The whole prefix is downloaded on first use: unsuitable for very large
      datasets.
    * Deletions are not propagated back to S3; ``.opendatasci/`` is never
      synced in either direction.
    * Code is passed to the runner via an environment variable, capping a
      single snippet at roughly 96 KB (Linux's 128 KB per-string limit).
    * ``on_stdout_line`` is called after the run completes, not live.
    * Commands find Python as ``python3`` on the interpreter's ``PATH``.
"""

import asyncio
import base64
import shlex
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

from opendatasci._utils.aws_utils import aws_call, aws_client
from opendatasci.sandbox.base import (
    RUNNER_SCRIPT,
    BaseStatelessSandbox,
    BaseStatelessSandboxFactory,
    SandboxExecResult,
    parse_runner_payload,
    runner_env,
)
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

__all__ = ["AgentCoreSandbox", "AgentCoreSandboxFactory"]

# AWS's built-in code interpreter. Workspace sync needs a custom one instead
# (see the module docstring).
DEFAULT_CODE_INTERPRETER = "aws.codeinterpreter.v1"

_CREDENTIAL_VARIABLES = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")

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
    env={{**os.environ, **{env!r}}},
    capture_output=True,
    text=True,
)
print(_ods.stdout + _ods.stderr)
"""

_SYNC_SNIPPET = """\
import json, os, boto3
bucket, prefix, root, state, internal, mode, creds = {args!r}
s3 = boto3.client("s3", **creds)
seen = json.load(open(state)) if os.path.exists(state) else {{}}

def sig(path):
    st = os.stat(path)
    return [st.st_mtime_ns, st.st_size]

if mode == "pull":
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(prefix):]
            if not rel or rel.endswith("/") or rel.split("/")[0] == internal:
                continue
            path = os.path.join(root, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            s3.download_file(bucket, obj["Key"], path)
            seen[rel] = sig(path)
else:
    for d, dirs, files in os.walk(root):
        if d == root:
            dirs[:] = [x for x in dirs if x != internal]
        for name in files:
            path = os.path.join(d, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if seen.get(rel) != sig(path):
                s3.upload_file(path, bucket, prefix + rel)
                seen[rel] = sig(path)
with open(state, "w") as f:
    json.dump(seen, f)
"""


def _sync_snippet(
    mode: str, bucket: str, prefix: str, root: str, state: str, creds: dict[str, str] | None = None
) -> str:
    """Python source that pulls (``mode="pull"``) or pushes (``"push"``) the workspace.

    *creds* are ``boto3.client`` keyword arguments; without them the
    interpreter's own role is used.
    """
    args = (bucket, prefix, root, state, OPENDATASCI_DIRNAME, mode, creds or {})
    return _SYNC_SNIPPET.format(args=args)


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"workspace_uri must be an s3:// URI, got {uri!r}")
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    if not bucket:
        raise ValueError(f"workspace_uri has no bucket: {uri!r}")
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return bucket, prefix


class AgentCoreSandbox(BaseStatelessSandbox):
    """A sandbox in one session of an AgentCore Code Interpreter.

    :class:`AgentCoreSandboxFactory` makes one and starts it. To use it on its own, call
    :meth:`start` first and :meth:`close` when done.

    Args:
        region_name: The interpreter's region. The default one when omitted.
        code_interpreter_identifier: The interpreter's ID. To copy a workspace, it must
            be a custom one that reaches S3.
        session_timeout_seconds: How long a session may last. AWS's default when omitted.
        client: A boto3 ``bedrock-agentcore`` client. One with the default credentials
            when omitted.
        workspace_uri: The workspace to copy, as ``s3://<bucket>/<prefix>/``.
        session: The tenant's boto3 session, e.g. from
            :func:`~opendatasci.aws_credentials.assume_role_session`: the code has its
            permissions. When omitted, it has those of the interpreter's own role.
    """

    def __init__(
        self,
        *,
        region_name: str | None = None,
        code_interpreter_identifier: str = DEFAULT_CODE_INTERPRETER,
        session_timeout_seconds: int | None = None,
        client: Any | None = None,
        workspace_uri: str | None = None,
        session: Any | None = None,
    ) -> None:
        if client is None:
            client = aws_client("bedrock-agentcore", region_name=region_name)
        self._client = client
        self._identifier = code_interpreter_identifier
        self._session_timeout = session_timeout_seconds
        self._s3 = _parse_s3_uri(workspace_uri) if workspace_uri else None
        self._session = session

        self._workspace = f"{_SESSION_DIR}/workspace"
        self._runner = f"{_SESSION_DIR}/runner.py"
        self._sync_state = f"{_SESSION_DIR}/sync.json"

        self._session_id: str | None = None
        self._initialized = False
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Start the interpreter session."""
        kwargs: dict[str, Any] = {"codeInterpreterIdentifier": self._identifier}
        if self._session_timeout is not None:
            kwargs["sessionTimeoutSeconds"] = self._session_timeout
        response = await aws_call(self._client.start_code_interpreter_session, **kwargs)
        self._session_id = response["sessionId"]

    async def close(self) -> None:
        """Stop the interpreter session (files not yet pushed are lost)."""
        if self._session_id is None:
            return
        session_id, self._session_id = self._session_id, None
        await aws_call(
            self._client.stop_code_interpreter_session,
            codeInterpreterIdentifier=self._identifier,
            sessionId=session_id,
        )

    async def execute_python(
        self,
        code: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxExecResult:
        try:
            await self._ensure_initialized()
            raw = await self._python(
                _RUN_SNIPPET.format(
                    runner=self._runner,
                    workspace=self._workspace,
                    env={**runner_env(code, self._workspace), **await self._aws_env()},
                )
            )
            await self._sync("push")
            result = SandboxExecResult.from_runner_payload(parse_runner_payload(raw), code)
            if on_stdout_line is not None:
                for line in result.stdout.splitlines():
                    await on_stdout_line(line)
            return result
        except Exception as exc:
            error = f"AgentCoreError: {exc}\n{traceback.format_exc()}"
            return SandboxExecResult(success=False, error=error, code=code)

    async def execute_command(
        self,
        command: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        expose_port: int | None = None,
    ) -> SandboxExecResult:
        if expose_port is not None:
            error = "AgentCore sandboxes can't expose ports to the user."
            return SandboxExecResult(success=False, error=error, code=command)
        try:
            await self._ensure_initialized()
            exports = "".join(
                f"export {name}={shlex.quote(value)}; "
                for name, value in (await self._aws_env()).items()
            )
            text, structured, _ = await self._invoke(
                "executeCommand", {"command": f"{exports}cd {self._workspace} && {command}"}
            )
            await self._sync("push")
            stdout = structured.get("stdout", text)
            if on_stdout_line is not None:
                for line in stdout.splitlines():
                    await on_stdout_line(line)
            return SandboxExecResult.from_cli(
                command,
                stdout=stdout,
                stderr=structured.get("stderr", ""),
                exit_code=structured.get("exitCode", 0),
            )
        except Exception as exc:
            return SandboxExecResult(success=False, error=f"AgentCoreCLIError: {exc}", code=command)

    @property
    def platform(self) -> str:
        return "Linux"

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
            runner = await asyncio.to_thread(RUNNER_SCRIPT.read_bytes)
            runner_b64 = base64.b64encode(runner).decode("ascii")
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
            env = await self._aws_env()
            creds = {name.lower(): env[name] for name in _CREDENTIAL_VARIABLES if name in env}
            await self._python(
                _sync_snippet(mode, bucket, prefix, self._workspace, self._sync_state, creds)
            )

    async def _aws_env(self) -> dict[str, str]:
        """The session's current credentials as ``AWS_*`` variables, read afresh every call."""
        session = self._session
        if session is None:
            return {}
        frozen = await aws_call(lambda: session.get_credentials().get_frozen_credentials())
        env = dict(zip(_CREDENTIAL_VARIABLES, (frozen.access_key, frozen.secret_key, frozen.token)))
        if session.region_name:
            env["AWS_DEFAULT_REGION"] = env["AWS_REGION"] = session.region_name
        return env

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

        return await aws_call(call)


class AgentCoreSandboxFactory(BaseStatelessSandboxFactory):
    """Makes sandboxes in an AgentCore Code Interpreter, one session each.

    It works with a workspace in S3. Make one factory per tenant.

    Args:
        region_name: The interpreter's region. The default one when omitted.
        code_interpreter_identifier: The interpreter's ID. To copy a workspace, it must
            be a custom one that reaches S3.
        session_timeout_seconds: How long a session may last. AWS's default when omitted.
        client: A boto3 ``bedrock-agentcore`` client. One with the default credentials
            when omitted.
        session: The tenant's boto3 session, e.g. from
            :func:`~opendatasci.aws_credentials.assume_role_session`: the code has its
            permissions. When omitted, it has those of the interpreter's own role, which
            every tenant then shares.
    """

    def __init__(
        self,
        *,
        region_name: str | None = None,
        code_interpreter_identifier: str = DEFAULT_CODE_INTERPRETER,
        session_timeout_seconds: int | None = None,
        client: Any | None = None,
        session: Any | None = None,
    ) -> None:
        self._kwargs: dict[str, Any] = {
            "region_name": region_name,
            "code_interpreter_identifier": code_interpreter_identifier,
            "session_timeout_seconds": session_timeout_seconds,
            "client": client,
            "session": session,
        }

    @asynccontextmanager
    async def create(
        self, workspace: str | None = None, *, session_temp_dir: Path | None = None
    ) -> AsyncIterator[AgentCoreSandbox]:
        sandbox = AgentCoreSandbox(**self._kwargs, workspace_uri=workspace)
        await sandbox.start()
        try:
            yield sandbox
        finally:
            await sandbox.close()
