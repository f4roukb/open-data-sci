# Background Tasks

The agent can delegate work to concurrent sub-agents via its internal `task` tool. Each spawned worker runs in its own sandbox, so commands across workers are genuinely parallelized, not just interleaved. By default (`run_mode="foreground"`) this blocks until every subtask finishes and returns the combined result — visible in the stream as [`ToolCallEvent`/`SubagentEvent`/`TaskDoneEvent`](../guides/events.md). For long-running subtasks (heavy training runs, large-scale processing) the agent can instead schedule work in the background (`run_mode="background"`): each subtask becomes its own tracked task and the tool call returns immediately with a task ID, so the agent can keep the conversation moving and check back on it later.

This background-scheduling layer is backed by `opendatasci.tasks`.

## Data model

- **`BackgroundTaskRecord`** — a point-in-time snapshot of one background task: its `summary`, `status`, timestamps, its plain-text `activity` log (one entry per tool call the worker makes — see [Activity log](#activity-log) below), and its `result` or `error` once it reaches a terminal state.
- **`BackgroundTaskStatus`** — `running`, `completed`, `failed`, or `cancelled`.
- **`BackgroundTaskUpdate`** / **`BackgroundTaskUpdateKind`** — one event pushed against a task: `completed` (the task reached a terminal state — `status`/`result`/`error` are populated) or `progress` (a monitor's regex matched the task's activity — `monitor_id`/`pattern`/`matched_texts` are populated; see [Monitoring task activity](#monitoring-task-activity)). `BackgroundTaskUpdate.to_message()` renders either kind as the `TaskMessage` fed back to the model.

## Task manager

`agent.task_manager` is a **`BaseBackgroundTaskManager`** — the interface for querying and observing background work from outside the agent:

| Method | Use it to |
|---|---|
| `submit_task(work, summary)` | Create a `BackgroundTaskRecord` and schedule `work` to run against it, returning its `task_id`. `work` receives only the `task_id`, not the record — a task manager exposes reading tasks, not writing to them from the scheduling side. |
| `get_task(task_id)` | Look up one task's current record. |
| `list_tasks()` | List every tracked task. |
| `cancel_task(task_id)` | Request cancellation (best-effort). |
| `upsert_record(record)` | Insert or overwrite a `BackgroundTaskRecord` wholesale, keyed by `record.task_id`. For a worker running independently of the manager (e.g. in a different process) to report its own state back directly. |
| `push_activity(task_id, entry)` | Append one plain-text entry to a task's activity log (used internally by the `task` tool as a worker's tool calls complete). |
| `monitor_task(task_id, regex_patterns)` | Register one fire-once monitor per pattern against a task's activity log; returns a monitor ID per pattern. See [Monitoring task activity](#monitoring-task-activity). |
| `list_task_monitors(task_id)` | Return `{monitor_id: pattern}` for a task's currently active monitors. |
| `record_task_update(task_id, kind, ...)` | The single write path behind both delivery mechanisms below — store a `BackgroundTaskUpdate` and notify both the doorbell and the content buffer. Most callers use `push_activity`/`monitor_task` rather than this directly. |
| `listen_task_updates()` | `async for event in agent.task_manager.listen_task_updates(): task_id, update_id = event.task_id, event.update_id` — yields a `BackgroundTaskUpdateEvent` as soon as an update (a completion or a monitor match) is recorded against a task. Use this to show a notification or trigger your own follow-up logic without polling. Single-consumer: each update is delivered exactly once. |
| `pull_task_updates()` / `has_task_updates()` | Non-blocking (both async) drain of, or look at, the updates waiting in the manager's `updates_inbox` since the last pull — independent of `listen_task_updates()`, so each can have its own consumer without racing. |

While a turn is already in progress, the agent drains its own task manager automatically as work completes, so a result can change what it does next within the same turn rather than sitting unused until the turn ends. Starting a *new* turn to deliver a result — when the agent is otherwise idle, or once the current turn wraps up — is the driving caller's job: the bundled TUI does this for you by watching `listen_task_updates()` and kicking off a turn as soon as one is warranted, so if you're using the TUI you never need to think about this at all.

**Where updates wait.** Every manager takes an `updates_inbox`, a `BaseInbox[BackgroundTaskUpdate]` where updates wait until pulled; the default, `MemoryInbox`, is lost with the process. `create_desktop_agent()` passes a `DesktopInbox` in the session's temp folder (`<tmp>/opendatasci-<session_id>/inbox/task_updates/`), so the agent rebuilt after `/config` or `/resume` still gets them. A `DesktopInbox` drains a message by deleting its file.

**Where task details are kept.** `BaseBackgroundTaskManager` is only the interface. The bundled **`BackgroundTaskManager`** implements it, the same on the desktop and in the cloud: it runs tasks in-process via `asyncio`, and keeps their records, monitors and updates in the `BaseBackgroundTaskDetailsStore` it is given. **`DesktopBackgroundTaskDetailsStore`** keeps them in memory (pass `output_root` to also persist each result to `<output_root>/<task_id>.md`), and **`DynamoDBBackgroundTaskDetailsStore`** in DynamoDB (see [Deploying on AWS](cloud.md)). To keep them elsewhere — a database, a message broker — implement a store; to run tasks some other way, such as on a job queue, implement `BaseBackgroundTaskManager` itself. Driving a turn's start is always the caller's job regardless of implementation: build an `Invocation` tagged `origin=MessageOrigin.TASK` for a finished task's result and pass it to `astream()` alongside (or instead of) user text — see [Agent](../guides/run-turns.md).

## Activity log

Every background task accumulates a plain-text `activity` log on its `BackgroundTaskRecord`: one entry per tool call the worker makes, appended as each call completes. It's capped at 200 entries (oldest dropped first) and 32,768 characters per entry (the rest of a longer entry is cut and marked `... (truncated)`) to bound memory on a long-running worker, and it's readable through the `check_task` tool without any extra setup.

## Monitoring task activity

Rather than relying on a worker to proactively narrate its own progress, the scheduling agent can register a **monitor** — a regex checked against every future activity entry on a task. `monitor_task(task_id, regex_patterns)` registers one monitor per pattern and returns their `monitor_id`s. A monitor is **fire-once**: the first activity entry that matches produces a `BackgroundTaskUpdateKind.PROGRESS` update, delivered through the same channel a completion uses, and the monitor is then removed — call `monitor_task` again to keep watching for that pattern. If a monitor for a given pattern is already registered on a task, registering it again is a no-op that returns the existing monitor's ID rather than creating a duplicate. Two *distinct* monitors never share an ID, whether on the same task or across different tasks.


This is exposed to the agent as the `monitor_task` tool, alongside `check_task`/`list_tasks`/`stop_task` — see `opendatasci.tools.tasks.create_task_management_tools`.

## WorkerAgent

`WorkerAgent` is the sub-agent spawned internally when OpenDataSci delegates subtasks to concurrent workers. You do not normally construct this directly.

Workers run concurrently by design, each in its own sandbox, so their commands each spawn a dedicated subprocess — the compute-bound work itself is genuinely parallelized across simultaneous executions, not just interleaved.

A subtask can run in one of two modes. In the foreground, it runs to completion and returns its result immediately, blocking the conversation until it's done — the right choice when OpenDataSci needs the result before it can proceed. In the background, it's scheduled instead: the tool call returns right away with a task ID, and OpenDataSci keeps the conversation moving while the work continues — the right choice for long-running work like heavy training runs or large-scale processing. `agent.task_manager` exposes the full task-tracking API for background subtasks, including `listen_task_updates()` for learning about completions without polling.

A background task's result reaches the model automatically if it finishes while the agent is already working on something else. If it finishes while the agent is idle, delivering it is up to whoever is driving the agent — the bundled TUI does this for you.

Workers get a subset of the [built-in tools](../guides/tools.md), minus `disabled_tools`: `execute` (foreground only, and it can't ask for approval, so nothing a worker runs is confirmed by the user), `list_python_packages`, `read_file`, `edit_file`, `write_file`, `list_skills` and `load_skill`; with a local workspace, `grep`, `list_workspace_files`, `web_search` and `fetch_url`; and with messaging, `list_agents` and `message_agent`. They also get the tools of the MCP servers whose `available_to` is `workers` or `all` ([MCP servers](../guides/mcp-servers.md#choose-who-gets-the-tools)).

Each worker has its own `agent_id` too. When the spawning agent has messaging, the `task` tool passes the worker the same `cross_session_manager`; the worker binds it to its ID and, while it runs, other agents — including other workers — can list and message it ([Agent Messaging](communication.md)).

::: opendatasci.agents.WorkerAgent
    options:
      show_root_heading: true
      show_source: false
      members:
        - ainvoke

## Reference

::: opendatasci.tasks.base.BackgroundTaskStatus
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.base.BackgroundTaskRecord
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.base.BackgroundTaskUpdateKind
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.base.BackgroundTaskUpdate
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.base.BackgroundTaskUpdateEvent
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.base.BaseBackgroundTaskManager
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.manager.BackgroundTaskManager
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.base.BaseBackgroundTaskDetailsStore
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.tasks.desktop.DesktopBackgroundTaskDetailsStore
    options:
      show_root_heading: true
      show_source: false
