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
    """The result of running Python or a shell command in a sandbox.

    Attributes:
        success: Whether it ran without an error.
        output: For Python, the ``repr`` of the variable named ``result``, if
            the code sets one.
        stdout: What it printed. For a command, its error stream too.
        error: What went wrong, or ``None``.
        code: The code or command.
        blocked_domains: The hosts it tried to reach but may not (see
            :meth:`BaseStatelessSandbox.allow_domains`), in the order first tried.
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
    """Runs Python code and shell commands for one agent session.

    Each run is independent: variables don't carry over from one to the next,
    but files in the workspace do.
    """

    @abstractmethod
    async def execute_python(
        self,
        code: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxExecResult:
        """Execute Python *code* and return the result.

        Args:
            code: The code.
            on_stdout_line: Awaited with each line the code prints, as it prints
                it, e.g. to follow a long run.

        Returns:
            The result. Code that fails gives a failed result, not an exception.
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
        uses).

        Args:
            command: The command.
            on_stdout_line: As for :meth:`execute_python`.
            expose_port: Makes a server the command starts on this port reachable
                at ``http://127.0.0.1:<expose_port>`` on the host while it runs.
                Only for a sandbox that :attr:`can_expose_ports`; others return a
                failed result.

        Returns:
            The result. A command that fails gives a failed result, not an exception.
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
        :attr:`controls_network`.

        Args:
            domains: The domains to check.
        """
        return []

    async def allow_domains(self, domains: Sequence[str]) -> None:
        """Let code reach *domains* from now on.

        Args:
            domains: Host names, or ``*.example.com`` for subdomains.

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

        Raises:
            RuntimeError: The sandbox could not report its packages.
        """
        result = await self.execute_python(_LIST_PACKAGES_CODE)
        if not result.success:
            raise RuntimeError(result.error or "The sandbox could not list its packages.")
        return result.stdout.splitlines()

    async def close(self) -> None:
        """Release what the sandbox holds, e.g. a connection. Nothing by default."""


class BaseStatelessSandboxFactory(ABC):
    """Creates the sandboxes an agent and its workers run code in."""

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
    notebook's code cell.

    Attributes:
        execution_count: The number of the run, or ``None`` if it was never recorded.
        outputs: Its outputs, in the notebook format (nbformat v4).
    """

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
        """Run *code* and return its execution count and outputs, in the
        notebook format, nbformat v4 (``stream``, ``display_data``, ``execute_result`` and ``error``).

        A cell running past the timeout is interrupted, keeping the state; one
        that can't be is stopped and the interpreter starts over. Either way,
        the outputs end with an ``error`` output saying so. The execution count
        is ``None`` when the code never ran to an end the interpreter recorded.

        Args:
            code: The code of the cell.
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
