# Create an agent

`create_desktop_agent` gives you an agent for a file or a directory on your machine, with everything it needs: sandbox, Python environment, skills, notebooks, memory and saved conversations.

```python
from opendatasci import create_desktop_agent

async with create_desktop_agent("sales.csv") as agent:
    ...  # run turns
```

- **The path** is a file or a directory. For a file, the agent works in the directory that holds it, and can use the other files there.
- **`async with` is required.** It starts the sandbox and opens the saved conversation, then closes them.
- **The Python environment must exist already.** Build it once per machine: [Installation](../get-started/installation.md#set-up-the-agents-python-environment).

Choose the model and other settings with `config`:

```python
from opendatasci import OpenDataSciConfig, create_desktop_agent

config = OpenDataSciConfig(provider="openai", model="gpt-6.2-sol")

async with create_desktop_agent("sales.csv", config=config) as agent:
    ...
```

Next, [run turns](run-turns.md) with it.

## Process many files

Create one agent per file, so that each gets a conversation of its own. This uses `run_unattended`, from [Questions and approvals](questions-and-approvals.md#run-unattended), because nobody is there to answer:

```python
import asyncio
from pathlib import Path

from opendatasci import create_desktop_agent


async def main() -> None:
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    for path in Path("data").glob("*.csv"):
        async with create_desktop_agent(path) as agent:
            task = f"Write a short report on {path.name}."
            report = await run_unattended(agent, task)
        (reports / f"{path.stem}.md").write_text(report)


asyncio.run(main())
```

These agents share the workspace `data/`, and so the notes they take about its datasets.

## Keep an agent open

In a notebook or an app, a conversation outlives any one block of code. Open the agent with an `AsyncExitStack`, and close it when you are done:

```python
from contextlib import AsyncExitStack

from opendatasci import create_desktop_agent

stack = AsyncExitStack()
agent = await stack.enter_async_context(create_desktop_agent("sales.csv"))

# ... run turns, from any cell or request handler ...

await stack.aclose()
```

Use one agent per conversation, and run one turn at a time on it.

## Choose every part yourself

`create_desktop_agent` builds an `Agent` from the desktop implementations. Build the `Agent` yourself to replace some of them, for example to [serve agents from AWS](../deploy/aws.md) or [use your own backend](../deploy/own-backend.md):

```python
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from opendatasci import Agent, DesktopWorkspace, OpenDataSciConfig
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.sandbox.desktop import DesktopSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks import BackgroundTaskManager
from opendatasci.tasks.desktop import (
    DesktopBackgroundTaskDetailsStore,
    worker_outputs_dir,
)

config = OpenDataSciConfig()
path = Path("data").resolve()
task_store = DesktopBackgroundTaskDetailsStore(
    output_root=worker_outputs_dir("s1")
)

async with Agent(
    workspace=DesktopWorkspace(path),
    session_id="s1",
    tenant_id="me",
    context_store=DesktopContextStore(path),
    skill_store=DesktopSkillStore(mode=OpenDataSciMode.DESKTOP),
    background_task_manager=BackgroundTaskManager(task_store),
    sandbox_factory=DesktopSandboxFactory(
        operating_system=config.operating_system
    ),
    checkpointer=MemorySaver(),
    config=config,
) as agent:
    ...
```

Everything that holds state is required, so nothing is kept somewhere you didn't choose. The rest is off unless you pass it. In this example, there is no managed Python environment (code runs with your own interpreter), no notebooks, no computer use, no MCP servers and no messaging.

| Argument | What it decides | Guide |
|---|---|---|
| `workspace` | Where the data is | [Workspace](workspace.md) |
| `session_id`, `tenant_id` | Whose conversation it is | [Saved conversations](saved-conversations.md) |
| `checkpointer`, `durability` | Where and when the conversation is saved | [Saved conversations](saved-conversations.md#save-them-somewhere-else) |
| `context_store` | Where dataset profiles and notes are kept | [Memory](memory.md) |
| `skill_store` | Which skills the agent has | [Skills](skills.md) |
| `background_task_manager` | How background work is tracked | [Background tasks](background-tasks.md) |
| `sandbox_factory`, `python_env` | Where code runs, and with which packages | [Run code in a sandbox](sandbox.md), [Python environment](python-environment.md) |
| `notebook_manager` | Notebook mode | [Notebooks](notebooks.md) |
| `computer_use_manager` | Computer-use mode | [Computer use](computer-use.md) |
| `mcp_server_store` | MCP servers | [MCP servers](mcp-servers.md) |
| `cross_session_manager`, `agent_id` | Messages between agents | [Agent messaging](agent-messaging.md) |
| `tools`, `tool_outputs` | The agent's tools | [Ask from your own tools](questions-and-approvals.md#ask-from-your-own-tools), [Show the model an image](tool-outputs.md) |
| `pull_user_messages` | Messages sent while it works | [Run turns](run-turns.md#send-messages-while-it-works) |

All of them are described with [`Agent`](run-turns.md#reference).

## Reference

::: opendatasci.create_desktop_agent
