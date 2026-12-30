from typing import Any, Literal

from pydantic import Field

from opendatasci._utils.pydantic_utils import MutableStrictBaseModel


class BaseAgentStreamEvent(MutableStrictBaseModel):
    """Base class for all streaming agent events.

    ``type`` names the event, in the object and in its serialised form.
    """

    type: str


class ReasoningEvent(BaseAgentStreamEvent):
    """Extended-thinking / reasoning token(s)."""

    type: Literal["reasoning"] = "reasoning"
    content: str = ""


class TokenEvent(BaseAgentStreamEvent):
    """Regular response text token."""

    type: Literal["token"] = "token"
    content: str = ""


class ToolCallEvent(BaseAgentStreamEvent):
    """The agent is invoking a tool.

    ``task_summaries`` is populated only for ``task`` tool calls;
    ``summary`` carries the agent-provided summary argument for all other calls.
    ``args`` is everything the tool was called with, which may be long or
    private (file contents, code): pick what to show.
    """

    type: Literal["tool_call"] = "tool_call"
    args: dict[str, Any] = Field(default_factory=dict)
    tool: str = ""
    tool_call_id: str | None = None
    summary: str = ""
    task_summaries: list[str] = Field(default_factory=list)


class ToolCommunicationEvent(BaseAgentStreamEvent):
    """A progress message emitted by a tool before it returns."""

    type: Literal["tool_communication"] = "tool_communication"
    content: str = ""
    tool_call_id: str = ""
    tool_name: str = ""


class ToolResultEvent(BaseAgentStreamEvent):
    """A tool returned a result."""

    type: Literal["tool_result"] = "tool_result"
    content: str = ""
    tool_call_id: str | None = None
    is_error: bool = False


class TaskDoneEvent(BaseAgentStreamEvent):
    """A single concurrent worker finished."""

    type: Literal["task_done"] = "task_done"
    task_idx: int | None = None
    success: bool = True


class SubagentEvent(BaseAgentStreamEvent):
    """A worker started, or used a tool. :class:`TaskDoneEvent` tells when it ends.

    ``content`` is the worker's summary of its subtask for ``"task_started"``,
    and the tool's name for ``"task_tool_call"`` and ``"task_tool_result"``.
    """

    type: Literal["subagent_event"] = "subagent_event"
    content: str = ""
    task_idx: int | None = None
    event_type: Literal["task_started", "task_tool_call", "task_tool_result"]
    success: bool = True
    summary: str = ""


class InputRequiredEvent(BaseAgentStreamEvent):
    """The agent is paused at an interrupt and needs input from the user.

    ``content`` is the question.  Resume with ``resume_with_input(answer)``.
    """

    type: Literal["input_required"] = "input_required"
    content: str = ""
    choices: list[str] = Field(default_factory=list)


class ApprovalRequiredEvent(BaseAgentStreamEvent):
    """The agent is paused waiting for the user to approve an action: a
    command, a notebook cell to run, a cell to delete.

    ``command`` is the action, ``description`` a plain-language summary of
    what it does (LLM-generated for commands; may hold Markdown links), and ``heads_up`` warns about
    potential negative impact, empty when none was identified.  Resume with
    ``resume_with_approval(approved)``.
    """

    type: Literal["approval_required"] = "approval_required"
    command: str = ""
    description: str = ""
    heads_up: str = ""


class UsageEvent(BaseAgentStreamEvent):
    """Per-call token usage.

    All fields are ``None`` when not reported by the underlying provider for
    this event (e.g. incremental estimates omit cache fields).
    """

    type: Literal["usage"] = "usage"
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None


class ResponseEvent(BaseAgentStreamEvent):
    """Final assembled response for this turn (end-of-turn marker)."""

    type: Literal["response"] = "response"
    content: str = ""


class ErrorEvent(BaseAgentStreamEvent):
    """An unrecoverable error occurred."""

    type: Literal["error"] = "error"
    content: str = ""


AgentStreamEvent = (
    ReasoningEvent
    | TokenEvent
    | ToolCallEvent
    | ToolCommunicationEvent
    | ToolResultEvent
    | TaskDoneEvent
    | SubagentEvent
    | InputRequiredEvent
    | ApprovalRequiredEvent
    | UsageEvent
    | ResponseEvent
    | ErrorEvent
)
