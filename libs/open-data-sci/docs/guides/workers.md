# Workers

A **worker** is a helper the agent starts to do a part of its work. Several workers run at once, so three independent checks take about as long as one.

The agent decides by itself when to use them. You can also ask: "check each region separately, in parallel".

## What a worker can do

A worker gets one subtask, does it on its own, and returns the result to the agent. It sees neither the conversation nor the other workers' subtasks.

It works in the same workspace as the agent, on the same model, in a sandbox of its own. It has these tools:

| Tools | What for |
|---|---|
| `execute`, `list_python_packages` | Running commands, with the packages already installed |
| `read_file`, `edit_file`, `write_file` | Working with files |
| `grep`, `list_workspace_files` | Finding files, on the desktop |
| `web_search`, `fetch_url` | Using the web, on the desktop |
| `list_skills`, `load_skill` | Using [skills](skills.md) |
| `list_agents`, `message_agent` | [Writing to other agents](agent-messaging.md), when the agent can |

It also has the tools of the [MCP servers you give to workers](mcp-servers.md#choose-who-gets-the-tools).

!!! note "Workers don't ask you anything"
    A worker can't ask a question or an approval, so its commands run without one. They stay within the [sandbox limits](sandbox-limits.md).

## Wait for them or not

The agent either waits for its workers, or lets them run as [background tasks](background-tasks.md) and carries on.

When it waits, each worker has 5 minutes. Change this for longer work:

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig(worker_timeout_seconds=1800)  # or None: no limit
```

Workers in the background have no time limit.

To do without workers, turn off the `task` tool: `disabled_tools=["task"]`.

## Show their work

The agent's [events](events.md#all-events) include those of its workers. `task_idx` tells the workers of one call apart:

```python
from opendatasci import AgentStreamEvent


def show_workers(event: AgentStreamEvent) -> None:
    if event.type == "subagent_event" and event.event_type == "task_started":
        print(f"Worker {event.task_idx + 1}: {event.content}")
    elif event.type == "task_done":
        outcome = "done" if event.success else "failed"
        print(f"Worker {event.task_idx + 1}: {outcome}")
```

## Run a worker yourself

`WorkerAgent` runs one task with the tools you choose, without a conversation. Give it any LangChain chat model:

```python
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool

from opendatasci.agents import WorkerAgent
from opendatasci.models import Provider


@tool
def exchange_rate(currency: str) -> float:
    """The value of one unit of a currency, in euros."""
    return {"USD": 0.9, "GBP": 1.2}[currency]


async def convert(llm: BaseChatModel, provider: Provider, amount: str) -> str:
    worker = WorkerAgent(tools=[exchange_rate], llm=llm, provider=provider)
    return await worker.ainvoke(
        task=f"Convert {amount} to euros.",
        system_prompt="You convert amounts. Reply with the result.",
    )
```

## Reference

::: opendatasci.agents.WorkerAgent
    options:
      members:
        - ainvoke
