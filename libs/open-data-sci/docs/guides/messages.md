# What the model is sent

You don't need this page to use an agent. It explains how a conversation is kept short enough for the model, and how to look at it.

## How a conversation is kept short

The turn in progress is kept in full. When it ends, it is replaced with a summary: your message and the agent's answer word for word, and the work in between in short.

Each call to the model has, in this order:

1. The instructions for the current [mode](tools.md#modes).
2. The summary you asked for with [`compact_chat_history`](run-turns.md#free-up-context), if any.
3. The summaries of the last turns, 10 at most.
4. The agent's plan, if it made one.
5. The turn in progress.

What changes least comes first. This way, most of each call is the same as the one before, and providers charge less for that part. For the same reason, older summaries are dropped five at a time: the agent remembers the last 6 to 10 turns. Once it has 10, the summary you asked for goes too.

A turn can itself grow long. Past [`autocompaction_threshold`](settings.md#agent), its earlier steps are summarised.

What the agent must know for longer belongs in its [memory](memory.md) or in a [skill](skills.md).

## Look at the summaries

They are in the state of the agent's LangGraph graph:

```python
import json

from opendatasci import Agent


async def summaries(agent: Agent, session_id: str) -> list[str]:
    """The summaries of the last turns, as the model reads them."""
    thread_id = json.dumps([agent.tenant_id, session_id])
    config = {"configurable": {"thread_id": thread_id}}
    state = await agent.graph.aget_state(config)
    return [each.to_content() for each in state.values.get("turn_summaries", [])]
```

`chat_history_compaction` has the summary you asked for. The summary of the latest turn is added when the next one starts.

To show a conversation to your user, use [`get_transcript`](saved-conversations.md#show-it-again) instead.

## Messages

The messages in the state are LangChain messages, with where they came from (`origin`) and when (`created_at`):

| Class | What it holds |
|---|---|
| `UserMessage` | What the user wrote |
| `AgentMessage` | What the model wrote, and the tools it called |
| `TaskMessage` | The result of a [background task](../api/tasks.md) |
| `AgentToAgentMessage` | A message from [another agent](../api/communication.md) |
| `ToolOutputMessage` | What a tool [gives the model to look at](tool-outputs.md), such as an image |
| `SkillMessage` | A skill the agent loaded |
| `PlanMessage` | The agent's plan |
| `SummaryMessage` | The summary of a turn |
| `CompactionMessage` | The summary you asked for |

## Reference

### Messages

::: opendatasci.memory.messages.UserMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.AgentMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.TaskMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.AgentToAgentMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.ToolOutputMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.SkillMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.PlanMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.SummaryMessage
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.messages.CompactionMessage
    options:
      heading_level: 4
      show_bases: false

### Summaries

::: opendatasci.memory.chat_memory.ChatTurnSummary
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.chat_memory.ChatHistoryCompaction
    options:
      heading_level: 4
      show_bases: false

::: opendatasci.memory.chat_memory.ChatTurnContext
    options:
      heading_level: 4
      show_bases: false
