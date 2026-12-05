"""Abstract sandbox interface for Python and TUI code execution."""

import json
import re
import shlex
from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, Awaitable, Callable

from opendatasci._utils.pydantic_utils import MutableStrictBaseModel

# Marks the runner's final JSON-payload line within a sandboxed Python
# execution's combined stdout stream, so a streaming reader can tell "this
# line is progress output" from "this line is the terminal result" without
# waiting for EOF. Duplicated verbatim as a literal in
# ``sandbox/_runner.py``, which must stay a self-contained standalone script
# (see its module docstring) and so cannot import this module from inside
# the sandboxed subprocess.
PAYLOAD_SENTINEL: str = "###OPENDATASCI_PAYLOAD###"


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
    """Result of a single Python or TUI execution in the sandbox."""

    success: bool
    output: Any = None
    stdout: str = ""
    error: str | None = None
    code: str = ""


ALLOWED_CLI_COMMANDS: frozenset[str] = frozenset(
    {
        # Directory listing & navigation
        "ls",
        "dir",
        "pwd",
        "tree",
        # File viewing
        "cat",
        "head",
        "tail",
        "file",
        "stat",
        # Text search & discovery
        "grep",
        "find",
        "which",
        # Text processing (read-oriented)
        "cut",
        "sort",
        "uniq",
        "wc",
        "awk",
        "sed",
        "tr",
        "strings",
        # File comparison & checksums
        "diff",
        "cmp",
        "md5sum",
        "sha256sum",
        "shasum",
        # Structured data / binary inspection
        "jq",
        "xxd",
        "od",
        # General output & info
        "echo",
        "printf",
        "date",
        "uname",
        "printenv",
        "env",
        # Archive inspection (listing only)
        "unzip",
        "tar",
        "zip",
        # GitHub CLI — network scoped to GitHub's hosts only (see
        # SRTSandbox._make_cli_config); intended for read-oriented subcommands
        # (view/list/diff/search/api GET). Only the binary name is checked
        # here, so this trusts callers to stick to that contract rather than
        # write subcommands (create/merge/delete), same as the existing trust
        # placed in e.g. `tar`/`zip` being used for inspection only.
        "gh",
    }
)

_FORBIDDEN_CLI_OPERATORS: tuple[str, ...] = ("||", ";", "`", "$(", ">", "<")
_ALLOWED_CLI_SHELL_OPERATORS: frozenset[str] = frozenset({"|", "&&"})


def validate_cli_command(command: str) -> str | None:
    """Validate *command* against the TUI allowlist.

    Returns an error string describing the first violation found, or ``None``
    if the command is valid. This function is pure (no side effects) and can
    be called from tests directly.
    """
    command = command.strip()
    if not command:
        return "Empty command."

    for op in _FORBIDDEN_CLI_OPERATORS:
        if op in command:
            return f"Shell operator '{op}' is not allowed."

    use_shell = any(op in command for op in _ALLOWED_CLI_SHELL_OPERATORS)
    segments = re.split(r"&&|\|(?!\|)", command) if use_shell else [command]

    for seg in segments:
        seg = seg.strip()
        if not seg:
            return "Empty pipeline segment."
        try:
            parts = shlex.split(seg)
        except ValueError as exc:
            return f"Invalid command syntax: {exc}"
        cmd_name = Path(parts[0]).name.lower()
        if cmd_name not in ALLOWED_CLI_COMMANDS:
            sample = sorted(ALLOWED_CLI_COMMANDS)
            return (
                f"Command '{cmd_name}' is not allowed. "
                f"Permitted commands include: {', '.join(sample)}, … "
                f"({len(ALLOWED_CLI_COMMANDS)} total)"
            )

    return None


class BaseSandbox(ABC):
    """Code execution sandbox scoped to a single agent session.

    Responsible for running Python code and TUI commands and capturing
    output. Each :meth:`execute` call is independent — no Python-level state
    (variables, results) carries over from one call to the next; only the
    workspace filesystem persists across turns within the same conversation.
    """

    @abstractmethod
    async def execute(
        self,
        code: str,
        on_stdout_line: Callable[[str], Awaitable[None]] | None = None,
    ) -> SandboxExecResult:
        """Execute Python *code* and return the result.

        If *on_stdout_line* is given, it is awaited once per line of stdout
        the code produces, in the order produced, while execution is still
        in progress rather than only once the whole run has finished. Used
        to stream progress into a background task's activity log (e.g.
        :meth:`opendatasci.tasks.base.BackgroundTaskManagerBase.push_activity`)
        so a long-running background execution can be monitored mid-run.
        """

    @abstractmethod
    async def execute_cli(self, command: str) -> SandboxExecResult:
        """Execute a TUI *command* and return the result.

        Implementations must validate *command* against ``validate_cli_command``
        before running it and return a failed ``SandboxExecResult`` on violation.
        """

    @abstractmethod
    def reset(self) -> None:
        """Clear all session state (history, variables, results)."""

    async def close(self) -> None:
        """Release external resources held by this sandbox.

        The default implementation is a no-op. Override in sandboxes that
        manage external processes or connections (e.g. Docker containers).
        """


class BaseSandboxFactory(ABC):
    """Abstract factory that creates :class:`BaseSandbox` instances via async context managers.

    Callers must always acquire a sandbox through :meth:`create` so that
    teardown is guaranteed regardless of how the calling code exits::

        async with factory.create(workspace=workspace.get_reference()) as sandbox:
            result = await sandbox.execute(code)
        # sandbox.close() has been called here
    """

    @abstractmethod
    def create(self, workspace: str | None = None) -> AbstractAsyncContextManager["BaseSandbox"]:
        """Return an async context manager that yields a fresh :class:`BaseSandbox`.

        The sandbox is closed automatically when the context manager exits,
        whether by normal return, exception, or cancellation.

        Args:
            workspace: The reference of the workspace the sandbox should treat
                as its working directory (:meth:`BaseWorkspace.get_reference`:
                a local directory, or a URI such as ``s3://bucket/prefix/``
                for remote sandboxes). ``None`` gives a scratch directory.
        """
