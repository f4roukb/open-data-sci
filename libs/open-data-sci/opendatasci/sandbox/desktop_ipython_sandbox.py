"""Stateful desktop sandbox: one long-lived IPython interpreter in the SRT sandbox.

The interpreter (``_ipython_kernel.py``) is started once, wrapped by the same
:class:`~opendatasci.sandbox.desktop_sandbox.DesktopSandboxPolicy` as
:class:`~opendatasci.sandbox.desktop_sandbox.DesktopSandbox`'s Python code:
it may write only the workspace (``.opendatasci/`` excepted), has no network,
and gets the GPU when deep learning is on. Cells and their outputs travel as
JSON lines over its stdin/stdout, which work through the sandbox on Linux and
macOS, unlike Jupyter's ZMQ sockets.
"""

import asyncio
import itertools
import json
import shlex
import shutil
from pathlib import Path
from typing import IO, Any

from opendatasci.sandbox.base import BaseStatefulSandbox, StatefulExecResult
from opendatasci.sandbox.desktop_sandbox import (
    DesktopSandboxPolicy,
    spawn_kwargs,
    terminate_process_tree,
)

_KERNEL_SCRIPT = Path(__file__).parent / "_ipython_kernel.py"

_DEFAULT_TIMEOUT_SECONDS = 43200  # 12 hours, as for DesktopSandbox commands

# How long an interrupted cell may take to stop before the kernel is killed.
_INTERRUPT_GRACE_SECONDS = 5

# Largest single reply (all of a cell's outputs, figures included).
_REPLY_LIMIT_BYTES = 256 * 1024 * 1024


def _error(ename: str, evalue: str) -> dict[str, Any]:
    return {"output_type": "error", "ename": ename, "evalue": evalue, "traceback": []}


class _KernelDiedError(Exception):
    """The kernel exited or sent something other than a reply."""


class DesktopIPythonSandbox(BaseStatefulSandbox):
    """A sandboxed IPython interpreter whose state lasts until :meth:`restart`.

    Started on the first :meth:`execute_python`, and again after a restart or
    a crash. Its stderr goes to ``kernel.log`` in the session folder.

    Args:
        workspace_path: Where cells run and what they may write; ``None``
            uses a private session folder.
        timeout: Seconds a cell may run before it is interrupted.
        python_executable: The agent environment's interpreter, which needs
            ``ipython``. Defaults to the host's own.
        expose_accelerators: Give cells the GPU/NPU (Linux), for deep learning.
    """

    def __init__(
        self,
        workspace_path: Path | None = None,
        *,
        timeout: float | None = None,
        python_executable: Path | None = None,
        expose_accelerators: bool = False,
    ) -> None:
        self._policy = DesktopSandboxPolicy(
            workspace_path,
            python_executable=python_executable,
            expose_accelerators=expose_accelerators,
        )
        self._timeout = timeout if timeout is not None else _DEFAULT_TIMEOUT_SECONDS
        self._kernel_path = self._policy.session_dir / "ipython_kernel.py"
        self._process: asyncio.subprocess.Process | None = None
        self._log: IO[bytes] | None = None
        self._lock = asyncio.Lock()
        self._ids = itertools.count(1)

    async def execute_python(self, code: str) -> StatefulExecResult:
        async with self._lock:
            process = await self._running_kernel()
            request_id = next(self._ids)
            try:
                await self._send(process, {"id": request_id, "code": code})
                return await asyncio.wait_for(self._reply(process, request_id), self._timeout)
            except TimeoutError:
                return await self._interrupt_after_timeout(process, request_id)
            except asyncio.CancelledError:
                # Its reply, when it comes, is skipped by the next call (see _reply).
                await self._send_interrupt(process)
                raise
            except _KernelDiedError as exc:
                await self._stop()
                return StatefulExecResult(
                    outputs=[
                        _error(
                            "KernelDied",
                            f"{exc} Its variables are lost; the next cell starts a new kernel.",
                        )
                    ]
                )

    async def restart(self) -> None:
        async with self._lock:
            await self._stop()

    async def close(self) -> None:
        await self.restart()
        self._policy.remove()

    async def _running_kernel(self) -> asyncio.subprocess.Process:
        if self._process is not None and self._process.returncode is None:
            return self._process
        await self._stop()
        await self._policy.prepare()
        shutil.copy2(_KERNEL_SCRIPT, self._kernel_path)
        python = shlex.quote(str(self._policy.python_executable))
        command = f"{python} -I -u {shlex.quote(str(self._kernel_path))}"
        self._log = open(self._policy.session_dir / "kernel.log", "ab")  # noqa: SIM115 — closed in _stop
        self._process = await asyncio.create_subprocess_shell(
            await self._policy.wrap(command, cli=False),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=self._log,
            env=self._policy.env(),
            cwd=str(self._policy.working_dir),
            limit=_REPLY_LIMIT_BYTES,
            **spawn_kwargs(),
        )
        return self._process

    async def _interrupt_after_timeout(
        self, process: asyncio.subprocess.Process, request_id: int
    ) -> StatefulExecResult:
        await self._send_interrupt(process)
        try:
            result = await asyncio.wait_for(
                self._reply(process, request_id), _INTERRUPT_GRACE_SECONDS
            )
        except (TimeoutError, _KernelDiedError):
            await self._stop()
            return StatefulExecResult(
                outputs=[
                    _error(
                        "TimeoutError",
                        f"The cell ran past {self._timeout:g}s and could not be interrupted, so "
                        "the kernel was restarted: its variables are lost.",
                    )
                ]
            )
        result.outputs.append(
            _error(
                "TimeoutError",
                f"The cell ran past {self._timeout:g}s and was interrupted; variables are kept.",
            )
        )
        return result

    @staticmethod
    async def _send(process: asyncio.subprocess.Process, message: dict[str, Any]) -> None:
        assert process.stdin is not None
        try:
            process.stdin.write((json.dumps(message) + "\n").encode())
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise _KernelDiedError("The kernel stopped.") from exc

    async def _send_interrupt(self, process: asyncio.subprocess.Process) -> None:
        try:
            await self._send(process, {"interrupt": True})
        except _KernelDiedError:
            pass

    @staticmethod
    async def _reply(process: asyncio.subprocess.Process, request_id: int) -> StatefulExecResult:
        """The result of request *request_id*, skipping replies to earlier,
        cancelled ones."""
        assert process.stdout is not None
        while True:
            try:
                line = await process.stdout.readline()
            except ValueError as exc:  # a reply over _REPLY_LIMIT_BYTES
                raise _KernelDiedError("The cell's output was too large.") from exc
            if not line:
                raise _KernelDiedError("The kernel stopped.")
            try:
                reply = json.loads(line)
            except json.JSONDecodeError as exc:
                raise _KernelDiedError("The kernel sent an unreadable reply.") from exc
            if reply.get("id") == request_id:
                return StatefulExecResult(
                    execution_count=reply["execution_count"], outputs=reply["outputs"]
                )

    async def _stop(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            await terminate_process_tree(process)
        if self._log is not None:
            self._log.close()
            self._log = None
