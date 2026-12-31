# Quickstart

Ask the agent a question about a file, answer it when it needs you, then follow up.

This page assumes you have done every step of [Installation](installation.md), including the agent's Python environment.

## 1. Give it a key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

A `.env` file in the directory you run from works too. For another provider, see [Models and providers](../guides/models.md).

!!! warning "Keep a copy of your data"
    The agent works on your files where they are, and can change or delete them. See [what the sandbox does not protect](../guides/sandbox-limits.md#what-the-sandbox-does-not-protect).

## 2. Ask a question

```python
import asyncio

from opendatasci import Invocation, create_desktop_agent


async def main() -> None:
    async with create_desktop_agent("sales.csv") as agent:
        question = Invocation.from_text("What is the average revenue by region?")
        async for event in agent.astream(question):
            if event.type == "token":
                print(event.content, end="", flush=True)
            elif event.type == "error":
                print(f"\nError: {event.content}")


asyncio.run(main())
```

- `create_desktop_agent` takes a file or a directory. For a file, the agent works in the directory that holds it.
- `async with` starts the sandbox, and closes it at the end.
- `astream` runs one **turn**: it yields [events](../guides/events.md) until the agent has answered, or needs you.

## 3. Answer the agent

The agent can pause to ask a question, or to have an action approved. The stream then ends, and the turn waits for your answer. It can pause several times in a turn, so answer in a loop:

```python
from opendatasci import Agent, Invocation


async def ask(agent: Agent, text: str) -> str:
    """Run one turn, answering the agent from the terminal, and return its response."""
    response = ""
    events = agent.astream(Invocation.from_text(text))
    while True:
        async for event in events:
            if event.type == "response":
                response = event.content
            elif event.type == "input_required":
                print(event.content, event.choices)
            elif event.type == "approval_required":
                print(f"{event.description}\n{event.command}\n{event.heads_up}")
            elif event.type == "error":
                raise RuntimeError(event.content)

        if await agent.is_approval_required():
            events = agent.resume_with_approval(input("Approve? (y/n) ") == "y")
        elif await agent.is_user_input_required():
            events = agent.resume_with_input(input("Your answer: "))
        else:
            return response
```

Check `is_approval_required()` first: `is_user_input_required()` is true for both kinds of pause.

If nobody is there to answer, see [Run unattended](../guides/questions-and-approvals.md#run-unattended).

## 4. Follow up

Turns on the same agent share one conversation:

```python
from opendatasci import create_desktop_agent

async with create_desktop_agent("sales.csv") as agent:
    print(await ask(agent, "Profile this dataset."))
    print(await ask(agent, "Now train a baseline model on the revenue column."))
```

Files the agent's code writes go to `opendatasci/artifacts/`, and its notebooks to `opendatasci/notebooks/`, both beside your data.

## 5. Change the settings

Pass an `OpenDataSciConfig` to choose the model and everything else:

```python
from opendatasci import OpenDataSciConfig, create_desktop_agent

config = OpenDataSciConfig(provider="openai", model="gpt-6.2-sol")

async with create_desktop_agent("sales.csv", config=config) as agent:
    ...
```

Every setting also has an environment variable: see [Settings](../guides/settings.md).

## Next

- [Create an agent](../guides/create-an-agent.md): batch jobs, long-lived sessions
- [Run turns](../guides/run-turns.md): stopping, undoing, sending messages while it works
- [Events](../guides/events.md): everything the agent streams
- [Settings](../guides/settings.md) and [Models and providers](../guides/models.md)
- [Examples](https://github.com/f4roukb/open-data-sci/tree/main/libs/open-data-sci/examples): scripts, notebooks and a FastAPI service to run
