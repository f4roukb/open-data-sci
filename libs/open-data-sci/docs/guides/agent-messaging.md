# Agent messaging

Several agents can work in the same workspace at once: two conversations you have open, or an agent and its [workers](workers.md). They can find and write to each other, for example to agree on who edits a file.

Desktop agents on the same machine do this by themselves. A message reaches an agent after its current step.

## Deliver messages to an idle agent

A message that arrives **between turns** waits until your code starts a turn for it. Run this next to your app, for as long as the agent is open:

```python
import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable

from opendatasci import Agent, AgentStreamEvent
from opendatasci.agents import Invocation, MessageOrigin

Show = Callable[[AsyncIterator[AgentStreamEvent]], Awaitable[None]]


async def deliver_messages(
    agent: Agent, turn: asyncio.Lock, show: Show
) -> None:
    """Start a turn for the messages that arrive while the agent is idle."""
    mail = agent.cross_session_manager
    while mail is not None:
        await asyncio.sleep(1)
        if not await mail.has_messages():
            continue
        async with turn:  # hold this lock for your user's turns too
            if (await agent.get_transcript()).pending:
                continue  # it gets them once the user has answered
            messages = await mail.receive()
            if messages:
                text = "\n\n".join(each.for_recipient() for each in messages)
                news = Invocation.from_text(text, origin=MessageOrigin.AGENT)
                await show(agent.astream(news))
```

It works like [the one for background tasks](background-tasks.md#tell-the-agent-when-it-is-idle), and shares its lock.

## Write to agents from your code

```python
from opendatasci import Agent


async def tell_the_others(agent: Agent, text: str) -> list[str]:
    """Write to every other agent in the workspace, on behalf of this one."""
    if agent.cross_session_manager is None:
        return []
    return await agent.cross_session_manager.send(text, agent_id=None)
```

It returns the IDs of the agents it reached. `list_agents` lists those running. `agent.agent_id` is an agent's own ID, a new one each time unless you choose it with `Agent(agent_id="analyst1")`.

## Turn it on for an agent you build

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) needs a `cross_session_manager` for its workspace:

```python
from pathlib import Path

from opendatasci.communication.desktop import (
    DesktopCrossSessionCommunicationManager,
)

manager = DesktopCrossSessionCommunicationManager(Path("data"))
```

Give it to `Agent` as it is. The agent takes it under its own ID, and is listed to the others while it is open.

Messages are kept in the machine's temporary folder, not in your workspace, until they are read. The code agents run can't read or write them.

## Connect agents on several machines

Subclass `BaseCrossSessionCommunicationManager`, over a database or a message broker for example:

| Method | What it does |
|---|---|
| `for_agent` | Returns a manager that acts for one agent. The others are called on it |
| `agent_id` | Is that agent's ID, as a property |
| `start`, `stop` | List the agent to the others, and remove it |
| `list_agents` | Lists the others |
| `send` | Writes to one of them, or to all |
| `has_messages`, `receive` | Look for messages, and take them |

## Reference

::: opendatasci.communication.BaseCrossSessionCommunicationManager

::: opendatasci.communication.desktop.DesktopCrossSessionCommunicationManager
    options:
      members: false

::: opendatasci.communication.AgentInfo

::: opendatasci.communication.AgentType

::: opendatasci.communication.InterAgentMessage

::: opendatasci.communication.new_agent_id

::: opendatasci.communication.desktop.agent_messaging_dir
