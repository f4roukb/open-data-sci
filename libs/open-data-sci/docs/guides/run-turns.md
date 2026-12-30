# Run turns

A **turn** starts with a message to the agent and ends with its answer. In between, it plans, runs code and uses tools for as long as the work takes.

```python
from opendatasci import Agent, Invocation


async def run(agent: Agent) -> None:
    message = Invocation.from_text("Which region grew the most?")
    async for event in agent.astream(message):
        if event.type == "token":
            print(event.content, end="", flush=True)
        elif event.type == "error":
            print(f"\nError: {event.content}")
```

An `Invocation` is a message. `astream` yields [events](events.md), and its last one says how the turn went:

| Last event | What happened | What to do |
|---|---|---|
| `response` | The agent answered | Send the next message, if any |
| `input_required` | It asked a question | [Answer it](questions-and-approvals.md) |
| `approval_required` | It wants an action approved | [Answer it](questions-and-approvals.md) |
| `error` | The turn failed, e.g. the provider refused the request | Send another message, or [undo the turn](#undo-a-turn) first |

A failed turn is an event, not an exception, so check for it.

## Follow up

The agent remembers the conversation. Call `astream` again on the same agent:

```python
from opendatasci import Agent, Invocation


async def explore(agent: Agent) -> None:
    for message in ("Profile this dataset.", "Now plot what stands out."):
        async for event in agent.astream(Invocation.from_text(message)):
            ...
```

To send several messages at once, pass a list: they make one turn with one answer.

## Stop a turn

Run the turn in a task, and cancel it:

```python
import asyncio
from collections.abc import Coroutine
from typing import Any


async def run_for(seconds: float, turn: Coroutine[Any, Any, None]) -> None:
    task = asyncio.create_task(turn)
    done, _ = await asyncio.wait({task}, timeout=seconds)
    if not done:
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)
```

The agent remembers what it had done, so "carry on" works as your next message. To drop the turn instead, undo it.

## Undo a turn

```python
await agent.rewind_turn()
```

This removes the last turn from the conversation, including a question it was paused on. You can undo only one turn, and files it changed stay changed.

## Send messages while it works

Give the agent a function that returns the messages sent since it was last called. The agent calls it after each step, so your user can correct it without stopping it:

```python
from opendatasci import Agent, Invocation, create_desktop_agent

outbox: list[Invocation] = []


async def pull_user_messages() -> list[Invocation]:
    messages, outbox[:] = list(outbox), []
    return messages


def open_agent(path: str) -> Agent:
    return create_desktop_agent(path, pull_user_messages=pull_user_messages)


# From your UI, while a turn runs:
outbox.append(Invocation.from_text("Use the median, not the mean."))
```

A message sent after the agent's last step stays in `outbox`: when the turn ends, start another one with what is left.

## Free up context

Long conversations are summarised automatically. You can also do it yourself, and say what to keep:

```python
summary = await agent.compact_chat_history("Keep each model's AUC.")
```

To forget the conversation entirely, use `await agent.clear_chat_history()`. The agent's notes on your datasets stay.

## Deliver other messages

An invocation's `origin` tells the model who it is from. It is the user by default. Use `MessageOrigin.TASK` for the result of a [background task](../api/tasks.md) that finished while the agent was idle, and `MessageOrigin.AGENT` for a message from [another agent](../api/communication.md):

```python
from opendatasci.agents import Invocation, MessageOrigin

result = Invocation.from_text(
    "Training finished: AUC 0.91.", origin=MessageOrigin.TASK
)
```

## Reference

::: opendatasci.Agent
    options:
      members:
        - astream
        - resume_with_input
        - resume_with_approval
        - is_user_input_required
        - is_approval_required
        - rewind_turn
        - compact_chat_history
        - clear_chat_history
        - get_transcript
        - task_manager
        - cross_session_manager
        - workspace
        - builtin_tools
        - unreachable_mcp_servers
        - graph

::: opendatasci.Invocation

::: opendatasci.agents.MessageOrigin
