"""Abstract sandbox interface for running Python code and shell commands."""

import base64
import json
from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

from opendatasci._utils.pydantic_utils import MutableStrictBaseModel

# The standalone script every sandbox runs Python snippets through (see its
# module docstring), and the environment variables it reads them from.
RUNNER_SCRIPT: Path = Path(__file__).parent / "_runner.py"
_RUNNER_CODE_ENV = "OPENDATASCI_CODE_B64"
_RUNNER_WORKSPACE_ENV = "OPENDATASCI_WORKSPACE"

# Marks the runner's final JSON-payload line within a sandboxed Python
# execution's combined stdout stream, so a streaming reader can tell "this
# line is progress output" from "this line is the terminal result" without
# waiting for EOF. Duplicated verbatim as a literal in
# ``sandbox/_runner.py``, which must stay a self-contained standalone script
# (see its module docstring) and so cannot import this module from inside
# the sandboxed subprocess. The same goes for the variable names above.
PAYLOAD_SENTINEL: str = "###OPENDATASCI_PAYLOAD###"


def runner_env(code: str, workspace: str) -> dict[str, str]:
    """Environment variables that hand *code* and the *workspace* directory to
    ``sandbox/_runner.py``."""
    return {
        _RUNNER_CODE_ENV: base64.b64encode(code.encode("utf-8")).decode("ascii"),
        _RUNNER_WORKSPACE_ENV: workspace,
    }


def parse_runner_payload(raw_stdout: str, raw_stderr: str = "") -> dict[str, Any]:
    """Extract the JSON payload ``sandbox/_runner.py`` prints after
    :data:`PAYLOAD_SENTINEL` from a run's combined stdout.

    Uses the *last* sentinel occurrence, so user code that prints the literal
    itself cannot spoof the result. Raises ``ValueError`` if the payload is
    missing or malformed.
    """
    if not raw_stdout:
        detail = f"stderr: {raw_stderr}" if raw_stderr else "no output"
        raise ValueError(f"Sandbox runner returned no stdout payload ({detail}).")

    idx = raw_stdout.rfind(PAYLOAD_SENTINEL)
    if idx == -1:
        raise ValueError(f"Sandbox runner output carried no payload sentinel: {raw_stdout}")

    payload_text = raw_stdout[idx + len(PAYLOAD_SENTINEL) :].strip()
    try:
        parsed = json.loads(payload_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Sandbox runner payload was not valid JSON: {payload_text}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Sandbox runner payload was not a JSON object: {payload_text}")
    return parsed


class SandboxExecResult(MutableStrictBaseModel):
    """Result of a single Python or shell execution in the sandbox.

    ``blocked_domains`` lists the hosts the code tried to reach but may not
    (see :meth:`BaseStatelessSandbox.allow_domains`), in the order first tried.
    """

    success: bool
    output: Any = None
    stdout: str = ""
    error: str | None = None
    code: str = ""
    blocked_domains: list[str] = []

    @classmethod
    def from_runner_payload(cls, payload: dict[str, Any], code: str) -> "SandboxExecResult":
        """The result of running *code*, from the runner's parsed payload
        (see :func:`parse_runner_payload`)."""
        stdout = payload.get("stdout", "")
        if payload.get("success"):
            return cls(success=True, output=payload.get("result"), stdout=stdout, code=code)
        error = payload.get("error", "Unknown execution error")
        return cls(success=False, error=error, stdout=stdout, code=code)

    @classmethod
    def from_cli(
        cls, command: str, *, stdout: str, stderr: str, exit_code: int
    ) -> "SandboxExecResult":
        """The result of running CLI *command*: its output streams combined, failed
        unless *exit_code* is 0."""
        success = exit_code == 0
        return cls(
            success=success,
            stdout="\n".join(filter(None, [stdout, stderr])),
            error=None if success else f"Command failed (exit {exit_code})",
            code=command,
        )


# Prints one ``name==version`` line per installed distribution. Runs inside the
# sandbox, so it reports exactly what code executed there can import.
_LIST_PACKAGES_CODE = """\
from importlib.metadata import distributions

names = {f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata["Name"]}
print("\\n".join(sorted(names, key=str.lower)))
"""


class BaseStatelessSandbox(ABC):
    """Code execution sandbox scoped to a single agent session.

    Responsible for running Python code and shell commands and capturing
    output. Each :meth:`execute_python` call is independent — no Python-level state
    (variables, results) carries over from one call to the next; only the
    workspace filesystem persists across turns within the same conversation.
    """

    @abstractmethod
    async def execute_python(
        self,
        code: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxExecResult:
        """Execute Python *code* and return the result.

        If *on_stdout_line* is given, it is awaited once per line of stdout
        the code produces, in the order produced, while execution is still
        in progress rather than only once the whole run has finished. Used
        to stream progress into a background task's activity log (e.g.
        :meth:`opendatasci.tasks.base.BaseBackgroundTaskManager.push_activity`)
        so a long-running background execution can be monitored mid-run.
        """

    @abstractmethod
    async def execute_command(
        self,
        command: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
        expose_port: int | None = None,
    ) -> SandboxExecResult:
        """Run shell *command* in the workspace directory and return the result.

        Any command may run: the sandbox itself limits what it can reach.
        ``python3`` must run this sandbox's Python (the one :meth:`execute_python`
        uses). *on_stdout_line* works as for :meth:`execute_python`.

        With *expose_port*, a server the command starts on that port inside the
        sandbox is reachable at ``http://127.0.0.1:<expose_port>`` on the host
        while the command runs. Only for a sandbox that :attr:`can_expose_ports`;
        others return a failed result.
        """

    @property
    def can_expose_ports(self) -> bool:
        """Whether :meth:`execute_command` can expose a server's port to the host."""
        return False

    @property
    def controls_network(self) -> bool:
        """Whether code reaches only the domains this sandbox allows, which
        :meth:`allow_domains` extends. ``False``: the sandbox's network is fixed
        by its deployment, and the two methods below don't apply."""
        return False

    def disallowed_domains(self, domains: Sequence[str]) -> list[str]:
        """Those of *domains* (host names, or ``*.example.com`` patterns) code
        may not reach yet. Always empty when the sandbox doesn't
        :attr:`controls_network`."""
        return []

    async def allow_domains(self, domains: Sequence[str]) -> None:
        """Let code reach *domains* from now on.

        Raises:
            NotImplementedError: The sandbox doesn't :attr:`controls_network`.
        """
        raise NotImplementedError(f"{type(self).__name__} doesn't control network per domain.")

    @property
    @abstractmethod
    def platform(self) -> str:
        """The operating system commands run on, e.g. ``"Linux"`` or ``"macOS"``."""

    async def list_packages(self) -> list[str]:
        """The ``name==version`` of every package code run by this sandbox can import.

        Implemented on top of :meth:`execute_python`, so it works for any sandbox and
        always reflects the interpreter that actually runs the code.

        Raises:
            RuntimeError: The sandbox could not report its packages.
        """
        result = await self.execute_python(_LIST_PACKAGES_CODE)
        if not result.success:
            raise RuntimeError(result.error or "The sandbox could not list its packages.")
        return result.stdout.splitlines()

    async def close(self) -> None:
        """Release external resources held by this sandbox.

        The default implementation is a no-op. Override in sandboxes that
        manage external processes or connections (e.g. Docker containers).
        """


class BaseStatelessSandboxFactory(ABC):
    """Abstract factory that creates :class:`BaseStatelessSandbox` instances via async context managers.

    Callers must always acquire a sandbox through :meth:`create` so that
    teardown is guaranteed regardless of how the calling code exits::

        async with factory.create(workspace=workspace.get_reference()) as sandbox:
            result = await sandbox.execute_python(code)
        # sandbox.close() has been called here
    """

    @abstractmethod
    def create(
        self, workspace: str | None = None, *, session_temp_dir: Path | None = None
    ) -> AbstractAsyncContextManager["BaseStatelessSandbox"]:
        """Return an async context manager that yields a fresh :class:`BaseStatelessSandbox`.

        The sandbox is closed automatically when the context manager exits,
        whether by normal return, exception, or cancellation.

        Args:
            workspace: The reference of the workspace the sandbox should treat
                as its working directory (:meth:`BaseWorkspace.get_reference`:
                a local directory, or a URI such as ``s3://bucket/prefix/``
                for remote sandboxes). ``None`` gives a scratch directory.
            session_temp_dir: The session's temp folder on this machine, where
                its tools save results. A sandbox on this machine lets code
                read it, and no other session's; a remote one ignores it.
                ``None`` when the session keeps nothing on this machine.
        """


class StatefulExecResult(MutableStrictBaseModel):
    """What running code in a :class:`BaseStatefulSandbox` produced, as in a
    notebook's code cell: its execution count and its nbformat v4 outputs."""

    execution_count: int | None = None
    outputs: list[dict[str, Any]]


class BaseStatefulSandbox(ABC):
    """Python execution sandbox that keeps its state, like a Jupyter kernel.

    Every :meth:`execute_python` call runs in the same interpreter, so
    variables, imports and loaded data carry over from one call to the next,
    until :meth:`restart` or :meth:`close`. One call runs at a time. What code
    may reach is up to the implementation, as for :class:`BaseStatelessSandbox`.
    """

    @abstractmethod
    async def execute_python(self, code: str) -> StatefulExecResult:
        """Run *code* and return its execution count and outputs, as `nbformat v4 outputs
        <https://nbformat.readthedocs.io/en/latest/format_description.html#code-cell-outputs>`_
        (``stream``, ``display_data``, ``execute_result`` and ``error``).

        A cell running past the timeout is interrupted, keeping the state; one
        that can't be is stopped and the interpreter starts over. Either way,
        the outputs end with an ``error`` output saying so. The execution count
        is ``None`` when the code never ran to an end the interpreter recorded.
        """

    @abstractmethod
    async def interrupt(self) -> bool:
        """Interrupt the running code, as Jupyter's interrupt does: it stops with
        a ``KeyboardInterrupt`` error output and the state is kept.

        Returns:
            Whether code was running.
        """

    @abstractmethod
    async def restart(self) -> None:
        """Start over with a new interpreter: all state is lost."""

    async def close(self) -> None:
        """Release the interpreter and any external resources. A no-op by default."""
