# Agent Messaging

Several agents can work in the same workspace at once: separate sessions started by the user or someone else, and the workers those sessions start. Agent messaging lets them find and message each other, for example to agree who edits a shared file. It is available on the desktop, where agents share a machine; `create_desktop_agent()` wires it up for you.

## Agent IDs

Every agent has an `agent_id`, set when it is created: `Agent(agent_id=...)` and `WorkerAgent(agent_id=...)`, defaulting to a new 8-character ID from `new_agent_id()`, short enough for a model to copy reliably. It is separate from the session ID. A worker started by the `task` tool gets the first 8 hex characters of its background task ID, so it can be traced back to its task.

## Wiring

You create one manager for the workspace and pass it to the agent, which binds it to its own ID:

```python
from pathlib import Path

from opendatasci import Agent
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
from opendatasci.workspace.desktop import DesktopWorkspace

workspace_path = Path("./data")
async with Agent(
    workspace=DesktopWorkspace(workspace_path),
    cross_session_manager=DesktopCrossSessionCommunicationManager(workspace_path),
    agent_id="analyst1",  # optional
    # ...and the other dependencies, as in Agent
) as agent:
    print(agent.agent_id)  # analyst1
```

While the agent runs, it is listed to the other agents in the workspace and can use two tools:

- **`list_agents`** returns JSON: `{"your_agent_id": "3f9c2a7e", "agents": [{"agent_id": "1a2b3c4d", "agent_type": "worker", "started_at": "2026-12-06T09:14:02+00:00"}]}`. `agent_type` is `"agent"` for a session's main agent and `"worker"` for a worker one of them started.
- **`message_agent`** sends a message to one agent by ID, or to every other agent when the ID is omitted.

When the spawning agent has messaging, each worker it starts is an agent of its own while it runs, with the same two tools, so workers can message their parent, other sessions and each other.

## Receiving messages

A running agent picks messages up between tool calls. When it is idle, whoever drives it starts a turn for them; the bundled TUI does this, and never shows messages between agents in the chat. The recipient's model sees the usual metadata block, then:

```
Agent 3f9c2a7e messaged you:

Done with sales.csv, it's yours.
```

## Desktop implementation

`DesktopCrossSessionCommunicationManager` keeps its files in the system temp directory, since they only live as long as the agents do — never in the workspace:

```
<tmp>/opendatasci-<uid>/cross_session/messaging/<agent_id>/presence.json
<tmp>/opendatasci-<uid>/cross_session/messaging/<agent_id>/inbox/<timestamp_ns>-<message_id>.json
```

`presence.json` holds the agent's process ID, workspace, type and start time; only agents working in the same workspace see each other. Each message file holds `message_id`, `sender_id`, `content` and `sent_at`, written atomically and removed by the recipient when read. An agent whose process is gone is not listed, and its folder is removed when found. Code the agent runs in the SRT sandbox can neither read nor write this folder, so it cannot read other agents' messages or fake one.

## Custom backends

To let agents on different machines talk, implement `BaseCrossSessionCommunicationManager`. `for_agent(agent_id, agent_type)` returns a manager bound to one agent; the bound manager is an async context manager that lists the agent to others between `start()` and `stop()`, and implements `list_agents`, `send`, `receive` and `has_messages`.

## Reference

::: opendatasci.communication.base.BaseCrossSessionCommunicationManager
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.communication.desktop.DesktopCrossSessionCommunicationManager
    options:
      show_root_heading: true
      show_source: false
      members:
        - for_agent

::: opendatasci.communication.desktop.agent_messaging_dir
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.communication.base.AgentInfo
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.communication.base.AgentType
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.communication.base.InterAgentMessage
    options:
      show_root_heading: true
      show_source: false

::: opendatasci.communication.base.new_agent_id
    options:
      show_root_heading: true
      show_source: false
