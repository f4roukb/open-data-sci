# Background tasks

The agent can run long work in the background and stay available: a training run, a large download, a slow [notebook](notebooks.md) cell, or a [worker's](workers.md) subtask. Just ask: "train it in the background".

It follows its tasks with its own tools. When one finishes while the agent works, the agent is told after its current step.

When one finishes **between turns**, your code starts the turn that tells it. This page shows how, and how to follow tasks yourself.

## Tell the agent when it is idle

`listen_task_updates` waits for news of any task. Run this next to your app, for as long as the agent is open:

```python
import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone

from opendatasci import Agent, AgentStreamEvent
from opendatasci.agents import Invocation, MessageOrigin

Show = Callable[[AsyncIterator[AgentStreamEvent]], Awaitable[None]]


async def deliver_results(agent: Agent, turn: asyncio.Lock, show: Show) -> None:
    """Start a turn for each result that arrives while the agent is idle."""
    async for _ in agent.task_manager.listen_task_updates():
        async with turn:  # hold this lock for your user's turns too
            if (await agent.get_transcript()).pending:
                continue  # it gets the news once the user has answered
            updates = await agent.task_manager.pull_task_updates()
            if not updates:
                continue  # it was told during a turn
            content = [
                block
                for update in updates
                for block in update.to_message().content
            ]
            news = Invocation(
                content=content,
                created_at=datetime.now(timezone.utc),
                origin=MessageOrigin.TASK,
            )
            await show(agent.astream(news))
```

`show` displays a turn, as for one your user started. The lock keeps the two from running at once.

An update is given once: `pull_task_updates` returns those that neither you nor the agent has read. Have only one listener per agent.

## Wait for them before you close

In a script, let the work finish before you leave the agent's `async with` block:

```python
from opendatasci import Agent
from opendatasci.tasks import BackgroundTaskStatus


async def wait_for_tasks(agent: Agent) -> None:
    """Return once nothing runs in the background."""
    manager = agent.task_manager
    news = manager.listen_task_updates()
    while any(
        task.status is BackgroundTaskStatus.RUNNING
        for task in await manager.list_tasks()
    ):
        await anext(news)
```

To stop a task instead, use `await agent.task_manager.cancel_task(task.task_id)`.

## Look at a task

`list_tasks` and `get_task` return records:

```python
from opendatasci import Agent


async def print_tasks(agent: Agent) -> None:
    for task in await agent.task_manager.list_tasks():
        print(f"{task.summary}: {task.status}")
        if task.activity:
            print("  last output:", task.activity[-1][:200])
```

`activity` is what the task did so far: the output of a command, or each tool a worker used. The last 200 entries are kept.

## Hear about a task before it ends

`monitor_task` watches a task's activity for regular expressions. The agent has it as a tool, and you can use it too:

```python
await agent.task_manager.monitor_task(task_id, [r"epoch 50/", r"Error"])
```

The first match of each pattern gives one update, like a result does, and ends its watch.

## Start one yourself

Submit any coroutine, and the agent hears of its result like any other:

```python
from uuid import UUID

from opendatasci import Agent


async def refresh_in_background(agent: Agent) -> UUID:
    async def work(task_id: UUID) -> str:
        await agent.task_manager.push_activity(task_id, "Exporting orders")
        ...  # the work
        return "The warehouse export is ready in exports/orders.parquet."

    return await agent.task_manager.submit_task(work, "Export the warehouse")
```

## Keep them somewhere else

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) takes a `background_task_manager`. `BackgroundTaskManager` runs the tasks in your process, and you choose where it keeps two things:

- **Records,** in a `details_store`: `DesktopBackgroundTaskDetailsStore` in memory, or [`DynamoDBBackgroundTaskDetailsStore`](../deploy/aws.md) on AWS.
- **Updates** nobody has read yet, in an `updates_inbox`: `MemoryInbox`, or `DesktopInbox` for a folder, which outlives the process.

```python
from pathlib import Path

from pydantic import TypeAdapter

from opendatasci.inboxes.desktop import DesktopInbox
from opendatasci.tasks import BackgroundTaskManager, BackgroundTaskUpdate
from opendatasci.tasks.desktop import (
    DesktopBackgroundTaskDetailsStore,
    worker_outputs_dir,
)


def create_manager(session_id: str, updates: Path) -> BackgroundTaskManager:
    return BackgroundTaskManager(
        DesktopBackgroundTaskDetailsStore(worker_outputs_dir(session_id)),
        updates_inbox=DesktopInbox(updates, TypeAdapter(BackgroundTaskUpdate)),
    )
```

For another place, subclass one of these:

| Class | Methods to write |
|---|---|
| `BaseInbox` | `write`, `read` |
| `BaseBackgroundTaskDetailsStore` | `get_task`, `list_tasks`, `upsert_record` for records, `list_monitors`, `add_monitor`, `remove_monitor` for watched patterns, `store_update`, `publish_result` |
| `BaseBackgroundTaskManager` | All of its methods. Do this to run tasks elsewhere, such as on a job queue |

## Reference

### Managers

::: opendatasci.tasks.BaseBackgroundTaskManager
    options:
      heading_level: 4

::: opendatasci.tasks.BackgroundTaskManager
    options:
      heading_level: 4
      members: false

### Tasks

::: opendatasci.tasks.BackgroundTaskRecord
    options:
      heading_level: 4

::: opendatasci.tasks.BackgroundTaskStatus
    options:
      heading_level: 4

::: opendatasci.tasks.BackgroundTaskUpdate
    options:
      heading_level: 4

::: opendatasci.tasks.BackgroundTaskUpdateKind
    options:
      heading_level: 4

::: opendatasci.tasks.BackgroundTaskUpdateEvent
    options:
      heading_level: 4

::: opendatasci.tasks.RunMode
    options:
      heading_level: 4

### Stores

::: opendatasci.tasks.BaseBackgroundTaskDetailsStore
    options:
      heading_level: 4

::: opendatasci.tasks.desktop.DesktopBackgroundTaskDetailsStore
    options:
      heading_level: 4
      members: false

::: opendatasci.tasks.desktop.worker_outputs_dir
    options:
      heading_level: 4

### Inboxes

::: opendatasci.inboxes.BaseInbox
    options:
      heading_level: 4

::: opendatasci.inboxes.MemoryInbox
    options:
      heading_level: 4
      members: false

::: opendatasci.inboxes.desktop.DesktopInbox
    options:
      heading_level: 4
      members: false
