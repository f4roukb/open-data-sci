from typing import Any, Literal

from pydantic import Field

from opendatasci._utils.pydantic_utils import MutableStrictBaseModel


class BaseAgentStreamEvent(MutableStrictBaseModel):
    """Base class for all streaming agent events.

    Attributes:
        type: The event's name, in the object and in its serialised form.
    """

    type: str


class ReasoningEvent(BaseAgentStreamEvent):
    """A piece of the model's reasoning, from providers that return it (Claude
    models don't).

    Attributes:
        content: The text.
    """

    type: Literal["reasoning"] = "reasoning"
    content: str = ""


class TokenEvent(BaseAgentStreamEvent):
    """A piece of the agent's text: its final answer, or what it says between tools.

    Attributes:
        content: The text.
    """

    type: Literal["token"] = "token"
    content: str = ""


class ToolCallEvent(BaseAgentStreamEvent):
    """The agent calls a tool.

    Attributes:
        args: Everything the tool is called with, which may be long or private
            (file contents, code): pick what to show.
        tool: The tool's name.
        tool_call_id: Matches the call with its :class:`ToolResultEvent`.
        summary: What the call is for, in the agent's words. Empty for ``task``.
        task_summaries: For the ``task`` tool, what each worker is to do.
    """

    type: Literal["tool_call"] = "tool_call"
    args: dict[str, Any] = Field(default_factory=dict)
    tool: str = ""
    tool_call_id: str | None = None
    summary: str = ""
    task_summaries: list[str] = Field(default_factory=list)


class ToolCommunicationEvent(BaseAgentStreamEvent):
    """What the agent tells the user about the tool it is about to use. Comes
    before that tool's :class:`ToolCallEvent`.

    Attributes:
        content: The message.
        tool_call_id: The call it is about.
        tool_name: The tool's name.
    """

    type: Literal["tool_communication"] = "tool_communication"
    content: str = ""
    tool_call_id: str = ""
    tool_name: str = ""


class ToolResultEvent(BaseAgentStreamEvent):
    """A tool has finished.

    Attributes:
        content: What it returned to the model.
        tool_call_id: The call it answers.
        is_error: Whether its work failed, e.g. a command that exits with an error.
    """

    type: Literal["tool_result"] = "tool_result"
    content: str = ""
    tool_call_id: str | None = None
    is_error: bool = False


class TaskDoneEvent(BaseAgentStreamEvent):
    """A worker has finished.

    Attributes:
        task_idx: Which worker, among those of its ``task`` call.
        success: Whether it completed its subtask.
    """

    type: Literal["task_done"] = "task_done"
    task_idx: int | None = None
    success: bool = True


class SubagentEvent(BaseAgentStreamEvent):
    """A worker started, or used a tool. :class:`TaskDoneEvent` tells when it ends.

    Attributes:
        content: The worker's subtask when it starts, otherwise the tool's name.
        task_idx: Which worker, among those of its ``task`` call.
        event_type: What it did.
        success: Whether the tool worked, for ``"task_tool_result"``.
        summary: What the tool call is for, when the worker says so.
    """

    type: Literal["subagent_event"] = "subagent_event"
    content: str = ""
    task_idx: int | None = None
    event_type: Literal["task_started", "task_tool_call", "task_tool_result"]
    success: bool = True
    summary: str = ""


class InputRequiredEvent(BaseAgentStreamEvent):
    """The agent asks the user a question, and waits. Always the last event of its
    stream. Answer with :meth:`Agent.resume_with_input`.

    Attributes:
        content: The question.
        choices: Suggested answers. Any other text is accepted too.
    """

    type: Literal["input_required"] = "input_required"
    content: str = ""
    choices: list[str] = Field(default_factory=list)


class ApprovalRequiredEvent(BaseAgentStreamEvent):
    """The agent asks the user to approve an action (a command or a notebook cell
    to run, a package to install, ...), and waits. Always the last event of its
    stream. Answer with :meth:`Agent.resume_with_approval`.

    Attributes:
        command: The action itself, e.g. the command.
        description: What it does, in plain language. May hold Markdown links. A
            model writes it for commands, so show ``command`` too.
        heads_up: What could go wrong, or empty.
    """

    type: Literal["approval_required"] = "approval_required"
    command: str = ""
    description: str = ""
    heads_up: str = ""


class UsageEvent(BaseAgentStreamEvent):
    """The tokens a call to the primary model used.

    While the model writes, estimates may come first, without the cache fields.
    The call's last event has the final numbers. A field the provider didn't
    report is ``None``.

    Attributes:
        input_tokens: Tokens sent, cached ones included.
        output_tokens: Tokens written.
        cache_read_tokens: Of the input, those read from the provider's cache.
        cache_creation_tokens: Of the input, those written to it.
    """

    type: Literal["usage"] = "usage"
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None


class ResponseEvent(BaseAgentStreamEvent):
    """The agent's final answer. The last event of a finished turn.

    Attributes:
        content: The whole answer, which was also streamed as :class:`TokenEvent`.
    """

    type: Literal["response"] = "response"
    content: str = ""


class ErrorEvent(BaseAgentStreamEvent):
    """The turn failed, e.g. the provider refused the request. Always the last
    event of its stream.

    Attributes:
        content: What went wrong.
    """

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
"""Any event of a turn, for annotations and for reading serialised events back."""
