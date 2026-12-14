# Memory

OpenDataSci keeps conversation history as rolling turn summaries rather than raw messages. Completed turns are summarised and discarded; only the current in-progress turn is kept in full.

## Concepts

| Class | What it represents |
|-------|-------------------|
| `ChatTurnSummary` | A compressed record of a single completed turn. |
| `ChatHistoryCompaction` | A further-folded narrative produced by `Agent.compact_chat_history()`. |
| `ChatTurnContext` | The assembled messages fed to the LLM at the start of each turn — summaries, compaction recall, current plan, and the ongoing turn. |

## Inspecting memory from graph state

Turn summaries and the compaction record live in `AgentState` and can be read from a graph snapshot:

```python
import json

# The conversation's thread id is its tenant and session, as JSON.
thread_id = json.dumps([agent.tenant_id, session_id])
snapshot = agent.graph.get_state({"configurable": {"thread_id": thread_id}})
turn_summaries = snapshot.values.get("turn_summaries", [])
for record in turn_summaries:
    print(record.to_content())

compaction = snapshot.values.get("chat_history_compaction")
if compaction is not None:
    print(compaction.to_content())
```

## Message types

`opendatasci.memory.messages` defines typed LangChain message subclasses. Each carries a `created_at` timestamp. The principal user-facing type is `UserMessage`, which marks a message as originating from the user and flags interrupt replies via `is_input_on_interrupt`.

| Class | Base | Purpose |
|-------|------|---------|
| `UserMessage` | `HumanMessage` | A message from the user. |
| `CompactionMessage` | `HumanMessage` | A harness message carrying a compacted history recall block. |
| `AgentToAgentMessage` | `HumanMessage` | A message sent from OpenDataSci to a sub-agent. |
| `SummaryMessage` | `HumanMessage` | A harness message carrying a turn-summary recall block. |
| `PlanMessage` | `HumanMessage` | A harness message carrying the current session plan. |
| `TaskMessage` | `HumanMessage` | A worker's output delivered back to the main agent (e.g. a finished background task). |
| `ToolOutputMessage` | `HumanMessage` | What a tool leaves for the model after its step, such as a screenshot ([Computer Use](computer_use.md)). |
| `AgentMessage` | `AIMessage` | A message produced by the LLM agent. |

## Reference

::: opendatasci.memory.messages.UserMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.messages.CompactionMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.messages.AgentToAgentMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.messages.SummaryMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.messages.PlanMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.messages.TaskMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.messages.ToolOutputMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.messages.AgentMessage
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.chat_memory.ChatTurnContext
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.chat_memory.ChatTurnSummary
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.memory.chat_memory.ChatHistoryCompaction
    options:
      show_root_heading: true
      show_source: false

