# Agent

`Agent` is the core conversational AI agent. It orchestrates LLM calls, tool execution, concurrent workers, and rolling memory automatically, so you only need to send queries and consume the resulting stream.

## Lifecycle

The agent must be used as an async context manager. The sandbox is created on entry and closed on exit:

```python
from opendatasci import Invocation, create_desktop_agent

async with create_desktop_agent("data.csv") as agent:
    async for event in agent.astream(Invocation.from_text("Describe this dataset")):
        print(event)
```

To choose each dependency yourself, for example to serve agents from the cloud ([Deploying on AWS](cloud.md)), construct `Agent` directly. Every dependency that holds state is required, and `Agent` has no desktop defaults. This is roughly what `create_desktop_agent()` does, without messaging and the managed Python environment:

```python
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from opendatasci import Agent, Invocation, OpenDataSciConfig
from opendatasci.configs import OpenDataSciMode
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.sandbox.desktop import DesktopSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore, worker_outputs_dir
from opendatasci.tasks import BackgroundTaskManager
from opendatasci.workspace.desktop import DesktopWorkspace

config = OpenDataSciConfig(provider="anthropic")
path = Path("./data").resolve()
async with Agent(
    workspace=DesktopWorkspace(path),
    session_id="s1",
    tenant_id="me",  # who the agent works for: create_desktop_agent uses the OS user
    context_store=DesktopContextStore(path),
    skill_store=DesktopSkillStore(mode=OpenDataSciMode.DESKTOP),  # the built-in skills
    background_task_manager=BackgroundTaskManager(
        DesktopBackgroundTaskDetailsStore(output_root=worker_outputs_dir("s1"))
    ),
    sandbox_factory=DesktopSandboxFactory(operating_system=config.operating_system),
    checkpointer=MemorySaver(),  # in memory: use a shared one with several replicas
    config=config,
) as agent:
    async for event in agent.astream(Invocation.from_text("Analyse sales trends")):
        ...
```

The skill store's `mode` decides which skills are offered: `CLOUD` hides the desktop-only ones (see [Skills](skills.md)).

## Agent ID and messaging

Each agent has an `agent_id`, set on creation (`Agent(agent_id=...)`, a new short ID by default), separate from its session ID. Other agents working in the same workspace address it by that ID. Pass a `cross_session_manager` to let the agent list and message them; `create_desktop_agent()` does this on the desktop. See [Agent Messaging](communication.md).

## Streaming events

`agent.astream()` takes a single `Invocation` or a `list[Invocation]` and is an async generator that yields [`AgentStreamEvent`](types.md) objects as the agent works. A list is not multiple separate requests — every item is folded into one turn, producing exactly one response. See the [Events & Types](types.md) page for the full event taxonomy.

### Handling an interrupt

Some tools pause the agent and ask the user something before continuing — a free-text or multiple-choice question, or a yes/no approval request (to run a command or a notebook cell, or to delete a notebook cell). While paused, `astream()` cannot be used to start a new turn; resume with the dedicated method matching the event you received instead:

```python
async for event in agent.astream(invocation):
    if event.type == "input_required":
        choice = input(f"{event.content} [{', '.join(event.choices)}]: ")
        async for follow_up in agent.resume_with_input(choice):
            # process follow_up events as usual
            ...
    elif event.type == "approval_required":
        answer = input(f"{event.description} Allow? (y/n): ")
        async for follow_up in agent.resume_with_approval(answer.strip().lower().startswith("y")):
            ...
    elif event.type == "token":
        print(event.content, end="", flush=True)
    elif event.type == "response":
        print()
```

Approvals are asked by a `BaseHumanApprovalManager`, which implements `ask_for_command_approval(command)`, for commands and notebook cells, and `ask_for_approval(action, description, heads_up="")`, for actions the caller describes itself. The built-in `HumanApprovalManager` pauses the graph with `ask_user()` and an `ApprovalRequest`, as the `ask_user_mcq` tool does with an `InputRequest` (`opendatasci.agents.interrupts`); the request is stored in the checkpoint as plain JSON, so any checkpointer can hold it, and `pending_request()` reads it back.

## Managing conversation history

| Method | Description |
|--------|-------------|
| `clear_chat_history()` | Remove all messages and rolling memory summaries. |
| `rewind_turn()` | Remove only the last turn (user message + agent response) from the conversation. |
| `compact_chat_history(instructions=None)` | Fold all turn summaries and any existing compaction into a single `ChatHistoryCompaction` record, following the user's `instructions` if given (e.g. what to keep). Returns the compaction text. Use this instead of `clear_chat_history` when you want to preserve context across a long session. |
| `get_transcript()` | The conversation as the user saw it, to show it again (e.g. after resuming it): each turn's message and answer, whether earlier turns were compacted, and the question or approval it is paused on. |

```python
# After many turns, compact instead of clearing:
summary = await agent.compact_chat_history()
print("Compacted:", summary)

# Say what the summary must keep:
summary = await agent.compact_chat_history(instructions="Keep each model's AUC")
```

## Built-in tools

The tools the agent is given, by name: the names `disabled_tools` and `enabled_tools` take ([Configuration](config.md#tools)), and `agent.builtin_tools` lists, each with a short description. Some are given only when the agent has what they need.

| Tool | What it does | Given |
|------|--------------|-------|
| `execute` | Runs a shell command in the sandbox, in the foreground or the background; asks for approval only when the model sets `request_approval` (default `False`), which it is told to do for commands that could disrupt the user's device or work. On the desktop it also asks the user before code may reach a domain not yet allowed (`network_domains`), and can start a server the user opens on `http://127.0.0.1:<port>` (`serve_port`) | Always |
| `install_from_pypi` | Installs Python packages into the environment `execute` runs in | With a managed Python environment (desktop) |
| `list_python_packages` | Lists the sandbox's Python libraries and versions | Without a managed Python environment; always for workers |
| `read_file`, `edit_file`, `write_file` | Read, edit and write the workspace's text files; edits and overwrites need a read since the file last changed. `read_file` also reads `fetch_url`'s downloads by their full path, which can't be edited | Always |
| `view_image` | Shows the agent an image file of the workspace, such as a chart it saved, or one `fetch_url` downloaded. Needs a model that accepts images; turn it off with `disabled_tools` for one that doesn't | Local workspaces |
| `grep`, `list_workspace_files` | Search the workspace's text files; list its files and folders | Local workspaces |
| `profile_dataset` | Profiles a dataset (shape, types, nulls, distributions) | Local workspaces |
| `read_dataset_info`, `update_dataset_info` | Read and record what is known about a dataset, across sessions | Always |
| `query_database` | Runs SQL on a database of `desktop.database_connections`, outside the sandbox | Desktop, with `desktop.database_connections` |
| `list_remote_notebooks`, `download_remote_notebook`, `upload_remote_notebook`, `run_remote_notebook`, `check_remote_notebook_run`, `stop_remote_notebook_run` | Copy notebooks from and to the user's SageMaker Unified Studio project, and run them there; uploads and runs need their approval (see [Remote notebooks](remote_notebooks.md)) | With `desktop.sagemaker_project`, or a `remote_notebook_manager` |
| `list_skills`, `load_skill` | List the skills and load one, or a file bundled with it ([Skills](skills.md)) | Always |
| `switch_mode` | Enters plan, self-review, notebook or computer-use mode; `exit_plan_mode`, `exit_self_review_mode`, `exit_notebook_mode` and `exit_computer_use_mode` leave them and go with it | Always (notebook mode with a notebook manager, computer-use mode with a computer-use manager) |
| `list_notebooks`, `grep_notebook`, `read_notebook`, `read_notebook_cell`, `edit_notebook_cell`, `modify_notebook_cell_type`, `delete_notebook_cell`, `move_notebook_cell`, `clear_notebook_outputs`, `execute_notebook_cell`, `restart_notebook_kernel`, `interrupt_notebook_kernel` | Work in notebooks ([Notebooks](session.md#notebooks)) | In notebook mode, with a notebook manager |
| `open_file_on_screen`, `list_desktop_windows`, `take_screenshot` | Open workspace files in the user's apps and see their screen ([Computer Use](computer_use.md)) | In computer-use mode, with a computer-use manager and a local workspace |
| `task` | Spawns workers for independent subtasks ([Background Tasks](tasks.md)) | Always |
| `check_task`, `list_tasks`, `monitor_task`, `stop_task` | Follow and stop background tasks | Always |
| `list_agents`, `message_agent` | List and message the other agents in the workspace ([Agent Messaging](communication.md)) | With a `cross_session_manager` |
| `web_search`, `fetch_url` | Search the web, and fetch a URL into a session temp file whose path it returns; `fetch_url` sends the configured `fetch_url_credentials` to matching hosts | Local workspaces |
| `ask_user_mcq` | Asks the user a multiple-choice question, pausing the turn | Always |

MCP servers' tools come on top of these, for the servers available to the agent and in the modes each is enabled in ([Configuration](config.md#tools)).

---

## Reference

::: opendatasci.agents.agents.Agent
    options:
      show_root_heading: true
      show_source: false
      members:
        - astream
        - resume_with_input
        - resume_with_approval
        - is_user_input_required
        - is_approval_required
        - builtin_tools
        - rewind_turn
        - clear_chat_history
        - compact_chat_history
        - get_transcript

::: opendatasci.agents.agents.Transcript
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.agents.agents.ConversationTurn
    options:
      show_root_heading: true
      show_source: false

---

## Conversation state

The conversation lives in the graph checkpointer, keyed by `tenant_id` and `session_id`: agents given the same pair and a shared checkpointer carry on the same conversation, so a turn paused for input on one replica can be resumed on another. `clear_chat_history()` deletes the session's checkpoints, so the checkpointer must support `adelete_thread`. A checkpointer with a connection to open, such as `AsyncSqliteSaver.from_conn_string(...)`, can be passed as an async context manager: the agent opens it on entry and closes it on exit. For cloud or multi-process deployments, pass a shared one (e.g. DynamoDB, see [Deploying on AWS](cloud.md#checkpoints-dynamodbsaver)).

`durability` sets when a turn saves its state: `"async"` (the default) after every step, `"exit"` only when the turn ends, pauses for the user, fails or is stopped. `"exit"` writes far less, but a turn the process dies in is lost.

`create_desktop_agent()` saves each conversation to SQLite in the session's temporary folder, `<tmp>/opendatasci-<uid>/sessions/<session_id>/state/checkpoints/<session_id>.sqlite`, with `durability="exit"`. A later desktop session of the same workspace finds it with `list_desktop_conversations()` and carries it on with an agent of its `session_id`, in the same folder; this is what the TUI's `/resume` does. The temporary folder is cleared when the machine restarts, and so are the conversations.

```python
from opendatasci import create_desktop_agent
from opendatasci.agents.desktop_sessions import list_desktop_conversations

[latest, *_] = await list_desktop_conversations(workspace_dir)  # newest first
async with create_desktop_agent(workspace_dir, session_id=latest.session_id) as agent:
    transcript = await agent.get_transcript()
```

::: opendatasci.agents.desktop_sessions
    options:
      show_root_heading: true
      show_source: false
      members:
        - DesktopConversation
        - list_desktop_conversations
        - open_desktop_checkpointer

---

## WorkerAgent

`WorkerAgent` is the sub-agent spawned internally when OpenDataSci delegates subtasks to concurrent workers. You do not normally construct this directly.

Workers run concurrently by design, each in its own sandbox, so their commands each spawn a dedicated subprocess — the compute-bound work itself is genuinely parallelized across simultaneous executions, not just interleaved.

A subtask can run in one of two modes. In the foreground, it runs to completion and returns its result immediately, blocking the conversation until it's done — the right choice when OpenDataSci needs the result before it can proceed. In the background, it's scheduled instead: the tool call returns right away with a task ID, and OpenDataSci keeps the conversation moving while the work continues — the right choice for long-running work like heavy training runs or large-scale processing. `agent.task_manager` exposes the full task-tracking API for background subtasks, including `listen_task_updates()` for learning about completions without polling — see [Background Tasks](tasks.md).

A background task's result reaches the model automatically if it finishes while the agent is already working on something else. If it finishes while the agent is idle, delivering it is up to whoever is driving the agent — the bundled TUI does this for you — see [Background Tasks](tasks.md) for how.

Workers get a subset of the [built-in tools](#built-in-tools), minus `disabled_tools`: `execute` (foreground only, and it can't ask for approval, so nothing a worker runs is confirmed by the user), `list_python_packages`, `read_file`, `edit_file`, `write_file`, `list_skills` and `load_skill`; with a local workspace, `grep`, `list_workspace_files`, `web_search` and `fetch_url`; and with messaging, `list_agents` and `message_agent`. They also get the tools of the MCP servers whose `available_to` is `workers` or `all` ([Configuration](config.md#tools)).

Each worker has its own `agent_id` too. When the spawning agent has messaging, the `task` tool passes the worker the same `cross_session_manager`; the worker binds it to its ID and, while it runs, other agents — including other workers — can list and message it ([Agent Messaging](communication.md)).

::: opendatasci.agents.workers.WorkerAgent
    options:
      show_root_heading: true
      show_source: false
      members:
        - ainvoke
