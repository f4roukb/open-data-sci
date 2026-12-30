# Events

A turn is a stream of events: what the agent says, the tools it uses, and how the turn ends. Use them to show its work in your app.

```python
from opendatasci import AgentStreamEvent


def show(event: AgentStreamEvent) -> None:
    match event.type:
        case "token":
            print(event.content, end="", flush=True)
        case "tool_call":
            print(f"\n[{event.tool}] {event.summary}")
        case "tool_result" if event.is_error:
            print(f"\n[failed] {event.content[:200]}")
        case "error":
            print(f"\nError: {event.content}")
```

Tell events apart with `event.type`, or with `isinstance` and the classes in `opendatasci.streaming`.

## A turn, event by event

A question that needs one command gives this stream:

| `type` | Example | |
|---|---|---|
| `token` | "Let me look at the file." | The agent talks between tools too |
| `tool_communication` | "Reading the first rows" | Says what it is about to do |
| `tool_call` | `execute` | |
| `tool_result` | the command's output | Same `tool_call_id` as its call |
| `token` | "Revenue grew " | The answer, piece by piece |
| `token` | "in every region." | |
| `response` | "Revenue grew in every region." | The whole answer, and the end |

`usage` events come in between, when the provider reports token counts.

- **Every stream ends** with `response`, `input_required`, `approval_required` or `error`. The one exception is a conversation cleared while the turn ran: its stream just stops.
- **`response` repeats the answer** you already got as `token` events. Show one or the other.
- **Several tools can run at once.** Match a result with its call by `tool_call_id`.

## All events

| `type` | Class | When |
|---|---|---|
| `token` | `TokenEvent` | The agent writes |
| `reasoning` | `ReasoningEvent` | The model thinks, with providers that share it (not Claude) |
| `tool_communication` | `ToolCommunicationEvent` | Just before a tool call |
| `tool_call` | `ToolCallEvent` | A tool is called |
| `tool_result` | `ToolResultEvent` | A tool has finished |
| `subagent_event` | `SubagentEvent` | A [worker](../api/tasks.md) starts, or uses a tool |
| `task_done` | `TaskDoneEvent` | A worker has finished |
| `usage` | `UsageEvent` | The model reports the tokens it used |
| `input_required` | `InputRequiredEvent` | The agent [asks a question](questions-and-approvals.md) |
| `approval_required` | `ApprovalRequiredEvent` | The agent [asks for approval](questions-and-approvals.md) |
| `response` | `ResponseEvent` | The agent has answered |
| `error` | `ErrorEvent` | The turn failed |

## Send them to a frontend

Events are Pydantic models. Serialise them for a WebSocket or an SSE endpoint, and read them back in Python with their type:

```python
from pydantic import TypeAdapter

from opendatasci import AgentStreamEvent
from opendatasci.streaming import TokenEvent

line = TokenEvent(content="Revenue ").model_dump_json()
event = TypeAdapter(AgentStreamEvent).validate_json(line)
```

!!! warning "Choose what you forward"
    `ToolCallEvent.args` and `ToolResultEvent.content` hold whatever the tool was given and returned, including code and the contents of files.

## Count tokens

Estimates come while the model writes, then the final numbers of the call. Only the final ones have the cache fields:

```python
from opendatasci import AgentStreamEvent


def tokens_used(events: list[AgentStreamEvent]) -> tuple[int, int]:
    """The input and output tokens of a turn."""
    sent = written = 0
    for event in events:
        if event.type == "usage" and event.cache_read_tokens is not None:
            sent += event.input_tokens or 0
            written += event.output_tokens or 0
    return sent, written
```

This covers the agent's own calls to the primary model. Its workers and the secondary model aren't counted.

## Reference

::: opendatasci.AgentStreamEvent
    options:
      show_attribute_values: false

::: opendatasci.streaming.BaseAgentStreamEvent

### What the agent does

::: opendatasci.streaming.TokenEvent
    options:
      heading_level: 4

::: opendatasci.streaming.ReasoningEvent
    options:
      heading_level: 4

::: opendatasci.streaming.ToolCommunicationEvent
    options:
      heading_level: 4

::: opendatasci.streaming.ToolCallEvent
    options:
      heading_level: 4

::: opendatasci.streaming.ToolResultEvent
    options:
      heading_level: 4

::: opendatasci.streaming.SubagentEvent
    options:
      heading_level: 4

::: opendatasci.streaming.TaskDoneEvent
    options:
      heading_level: 4

::: opendatasci.streaming.UsageEvent
    options:
      heading_level: 4

### How the stream ends

::: opendatasci.streaming.ResponseEvent
    options:
      heading_level: 4

::: opendatasci.streaming.InputRequiredEvent
    options:
      heading_level: 4

::: opendatasci.streaming.ApprovalRequiredEvent
    options:
      heading_level: 4

::: opendatasci.streaming.ErrorEvent
    options:
      heading_level: 4

### Running the graph yourself

`Agent.astream` does this for you. If you run `Agent.graph` with LangGraph's own `astream_events`, an `AgentTurnStreamProcessor` turns what it yields into these events. Use one per turn.

::: opendatasci.streaming.AgentTurnStreamProcessor
    options:
      heading_level: 4
