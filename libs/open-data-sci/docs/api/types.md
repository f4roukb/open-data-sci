# Events & Types

## Stream event types

`Agent.astream()` yields strongly-typed event objects, all subclasses of
`BaseAgentStreamEvent`.  Import them from `opendatasci.streaming`.

```python
from opendatasci.streaming import (
    BaseAgentStreamEvent,
    ReasoningEvent,
    TokenEvent,
    ToolCallEvent,
    ToolCommunicationEvent,
    ToolResultEvent,
    TaskDoneEvent,
    SubagentEvent,
    InputRequiredEvent,
    ApprovalRequiredEvent,
    UsageEvent,
    ResponseEvent,
    ErrorEvent,
)
```

Each event has a `type` field (matching the table below), so compare
`event.type == "token"` or use `isinstance`. It is part of the serialised event,
so a frontend in another process can tell events apart, and Python can read them back:

```python
from pydantic import TypeAdapter

from opendatasci import AgentStreamEvent

line = event.model_dump_json()  # {"type": "token", "content": "..."}
event = TypeAdapter(AgentStreamEvent).validate_json(line)
```

### Event reference

| Class | `type` | Key fields | Description |
|-------|--------|------------|-------------|
| `ReasoningEvent` | `"reasoning"` | `content` | Reasoning text, from providers that return it (not Claude models, whose reasoning text is no longer returned) |
| `TokenEvent` | `"token"` | `content` | Incremental response text |
| `ToolCallEvent` | `"tool_call"` | `tool`, `args`, `tool_call_id`, `summary`, `task_summaries` | Agent is invoking a tool. `args` holds everything it was called with, which may be long or private (file contents, code): pick what to show rather than forwarding it whole |
| `ToolCommunicationEvent` | `"tool_communication"` | `content`, `tool_call_id`, `tool_name` | In-progress status from a long-running tool |
| `ToolResultEvent` | `"tool_result"` | `content`, `tool_call_id`, `is_error` | Tool returned its result; `is_error` when its work failed (e.g. a command's exit code isn't 0) |
| `TaskDoneEvent` | `"task_done"` | `task_idx`, `success` | A concurrent worker finished |
| `SubagentEvent` | `"subagent_event"` | `content`, `task_idx`, `event_type`, `success`, `summary` | A worker started (`event_type` `"task_started"`), called a tool (`"task_tool_call"`) or got its result (`"task_tool_result"`); `TaskDoneEvent` tells when it ends |
| `InputRequiredEvent` | `"input_required"` | `content`, `choices` | Agent paused at a free-text/choice interrupt; call `agent.resume_with_input(answer)` to resume |
| `ApprovalRequiredEvent` | `"approval_required"` | `command`, `description`, `heads_up` | Agent paused waiting for approval of an action — a command or notebook cell to run, or a notebook cell to delete (`command` is the action); call `agent.resume_with_approval(True)` or `agent.resume_with_approval(False)` to resume |
| `UsageEvent` | `"usage"` | `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_creation_tokens` | Token usage update (fields are `int \| None`) |
| `ResponseEvent` | `"response"` | `content` | End-of-turn marker with the full assembled response |
| `ErrorEvent` | `"error"` | `content` | Unrecoverable error |

`AgentStreamEvent` is exported as a union type alias of all the above for
use in type annotations.

### Handling each event type

```python
from opendatasci import Invocation
from opendatasci.streaming import (
    ApprovalRequiredEvent,
    InputRequiredEvent,
    ResponseEvent,
    TokenEvent,
    ToolCallEvent,
    UsageEvent,
    TaskDoneEvent,
    ErrorEvent,
)

async for event in agent.astream(Invocation.from_text("Analyse this dataset")):
    if isinstance(event, TokenEvent):
        print(event.content, end="", flush=True)

    elif isinstance(event, ToolCallEvent):
        print(f"\n→ {event.tool} …")

    elif isinstance(event, TaskDoneEvent):
        status = "done" if event.success else "failed"
        print(f"\n[worker {event.task_idx}] {status}")

    elif isinstance(event, InputRequiredEvent):
        ans = input(f"{event.content} ({'/'.join(event.choices)}): ")
        async for follow_up in agent.resume_with_input(ans):
            ...

    elif isinstance(event, ApprovalRequiredEvent):
        print(f"\nApproval required: {event.description}")
        if event.heads_up:
            print(f"Warning: {event.heads_up}")
        answer = input("Allow? (yes/no): ")
        async for follow_up in agent.resume_with_approval(answer.strip().lower().startswith("y")):
            ...

    elif isinstance(event, UsageEvent):
        print(f"tokens: {event.input_tokens} in / {event.output_tokens} out")

    elif isinstance(event, ResponseEvent):
        print()

    elif isinstance(event, ErrorEvent):
        print(f"\nError: {event.content}")
```

## Reference

::: opendatasci.streaming.events
    options:
      show_root_heading: false
      show_source: false
      members:
        - BaseAgentStreamEvent
        - ReasoningEvent
        - TokenEvent
        - ToolCallEvent
        - ToolCommunicationEvent
        - ToolResultEvent
        - TaskDoneEvent
        - SubagentEvent
        - InputRequiredEvent
        - ApprovalRequiredEvent
        - UsageEvent
        - ResponseEvent
        - ErrorEvent
