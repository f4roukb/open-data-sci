# API Reference

This section documents the full public Python API for `opendatasci`.

## What you can do with it

- **Run the agent** — build and converse with an agent via `create_desktop_agent()` or `Agent` directly.
- **Configure it** — choose a provider, model, and behaviour via `OpenDataSciConfig`.
- **Stream its output** — consume typed events (`AgentStreamEvent`) as the agent thinks, calls tools, and answers.
- **Point it at your data** — `DesktopWorkspace` (or your own `BaseWorkspace` backend) tells the agent where to find files.
- **Inspect and manage memory** — `ChatTurnContext` and friends let you reason about what the agent remembers.
- **Bring your own execution backend** — implement `BaseStatelessSandbox` / `BaseStatelessSandboxFactory` to run agent code somewhere other than the bundled desktop sandbox.
- **Serve it to other agents** — mount A2A protocol routes in your own ASGI app with `opendatasci.api.a2a` ([Serving over A2A](a2a.md)).
- **Let agents coordinate** — agents and workers sharing a workspace list and message each other ([Agent Messaging](communication.md)).
- **Run it on the desktop or in AWS** — the desktop defaults, or S3, DynamoDB and Bedrock AgentCore backends for a multi-tenant service ([Deploying on AWS](cloud.md)).
- **Embed the terminal experience** — `OpenDataSciTuiService` is the layer the TUI is built on, for embedding it elsewhere.

## Public API summary

All of the following are importable directly from `opendatasci`:

```python
from opendatasci import (
    create_desktop_agent,   # Factory: build a fully-wired desktop agent from a path
    Agent,                  # The agent class itself, for wiring your own dependencies
    Invocation,             # One user message for agent.astream()
    OpenDataSciConfig,      # Configuration dataclass
    DesktopWorkspace,         # Filesystem-backed workspace
    AgentStreamEvent,       # Streaming event dataclass
    SandboxExecResult,      # Code execution result dataclass
    ChatTurnContext,        # Assembled per-turn context (compaction + summaries + ongoing turn messages)
)
```

## Pages

| Page | What it covers |
|------|---------------|
| [create_desktop_agent](open_data_sci.md) | `create_desktop_agent()` — the recommended way to build an agent on the desktop |
| [Agent](agent.md) | Full agent class: `astream`, `rewind_turn`, `compact_chat_history`, interrupts, `WorkerAgent`, … |
| [OpenDataSciConfig](config.md) | All configuration fields and environment variable mappings |
| [TUI Service](session_manager.md) | `OpenDataSciTuiService` — service layer used by the terminal UI |
| [Memory](memory.md) | `ChatTurnContext`, `ChatTurnSummary`, `ChatHistoryCompaction`, message provenance tagging |
| [Workspace](workbench.md) | `BaseWorkspace`, `DesktopWorkspace` |
| [Skills](skills.md) | `Skill`, `SkillFile`, `BaseSkillStore`, `DesktopSkillStore` |
| [Sandbox & Execution](session.md) | `BaseStatelessSandbox`, `SandboxExecResult`, shell commands, `BaseStatefulSandbox`, `BaseNotebookManager` and the notebook tools |
| [Background Tasks](tasks.md) | `BackgroundTaskManagerBase`, `DesktopBackgroundTaskManager`, `BackgroundTaskRecord`, `BackgroundTaskStatus` — the data model behind background-scheduled worker subtasks |
| [Agent Messaging](communication.md) | `BaseCrossSessionCommunicationManager`, `DesktopCrossSessionCommunicationManager`, `AgentInfo`, `AgentType`, `InterAgentMessage`, `new_agent_id` — how agents and workers in a workspace find and message each other |
| [Computer Use](computer_use.md) | `BaseComputerUseManager`, `LinuxComputerUseManager`, `MacOSComputerUseManager`, `create_computer_use_manager`, the computer-use tools and `ToolOutputQueue`: opening the workspace's files in the user's apps and taking screenshots |
| [Python Environment](python_env.md) | `BasePythonEnv`, `DesktopPythonEnv`, `create_desktop_python_env`, `trusted_packages` — the desktop environment the agent's code runs in and installs into |
| [Serving over A2A](a2a.md) | `create_a2a_routes`, `agent_card` — serve an agent to other agents over the A2A protocol |
| [Deploying on AWS](cloud.md) | S3, DynamoDB and Bedrock AgentCore implementations for a stateless, multi-tenant service |
| [Events & Types](types.md) | `AgentStreamEvent` — all event types explained |

## Desktop and AWS cloud

OpenDataSci runs both on the desktop and in the AWS cloud. Every stateful dependency it relies on — where it stores data, where it runs code, where it keeps memory — sits behind an abstract interface, and each ships with a desktop implementation and, where it applies, an AWS one. Support for other cloud providers, technologies and stacks can be added the same way: implement the interface and the agent keeps working unchanged.

| Dependency | Utility | Abstraction | Desktop (shipped) | AWS (shipped) | Other open-source option | Other cloud option |
|---|---|---|---|---|---|---|
| Workspace | The dataset files and other workspace artifacts | `BaseWorkspace` | Directory on disk | `S3Workspace` (S3) | Object store (e.g., Ceph, MinIO) | GCS or Azure Blob Storage |
| Code execution | Running the agent's sandboxed shell commands, Python included | `BaseStatelessSandbox` | OS sandbox | `AgentCoreSandboxFactory` (Bedrock AgentCore) | gVisor | Fargate |
| Notebooks | The notebooks the agent writes and runs in notebook mode, each with its own kernel | `BaseNotebookManager` | `.ipynb` files in the workspace, run in an IPython sandbox | | | |
| Python environment | The interpreter and packages the agent's code runs with | `BasePythonEnv` | `uv` virtual environment | Provided by the sandbox | Conda | Container image |
| Project memory | Dataset profiles and notes | `BaseContextStore` | The workspace's `.opendatasci/` directory | `DynamoDBContextStore` (DynamoDB) | MongoDB | MongoDB Atlas |
| Conversation checkpoints | Conversation state, keyed by tenant and session, the plan and pending questions and approvals included | `BaseCheckpointSaver` (LangGraph) | In-memory saver | `DynamoDBSaver` (third-party, DynamoDB) | MongoDB | MongoDB Atlas |
| Background tasks | Running and tracking background tasks | `BackgroundTaskManagerBase` | In-process async tasks | `DynamoDBBackgroundTaskManager` (DynamoDB) | Celery + Valkey | Celery + SQS |
| Skill store | Skill folders shared across an agent fleet | `BaseSkillStore` | Skill folders on disk | `S3SkillStore` (S3) | Object store (e.g., Ceph, MinIO) | GCS or Azure Blob Storage |
| MCP servers | The MCP servers whose tools the agent discovers every turn | `BaseMCPServerStore` | `StaticMCPServerStore` (config, or the TUI's `mcp.json`) | `S3MCPServerStore` (S3) | | |
| Computer use | Opening the workspace's files in the user's apps and taking screenshots | `BaseComputerUseManager` | `LinuxComputerUseManager` (freedesktop, xdg-desktop-portal), `MacOSComputerUseManager` | | | |
| Agent messaging | Agents and workers in a workspace finding and messaging each other | `BaseCrossSessionCommunicationManager` | Files in the temp directory | | Valkey | SQS |
| Human approval channel | Collecting the user's approve/reject decision for guarded actions (`ask_for_command_approval`, `ask_for_approval`) | `HumanApprovalBaseManager` | TUI prompt | A2A `input-required` (`opendatasci.api.a2a`) | | |

The desktop implementations are the defaults; the AWS ones make a stateless, multi-tenant service — see [Deploying on AWS](cloud.md). Each implementation is independent, so a deployment can mix them per dependency. The last two columns are routes to other providers and stacks; where it fits, the same technology carries across rows instead of pulling in something new per dependency: MongoDB covers both project memory and checkpoints, Valkey covers both the task queue and agent messaging, and the same object store covers both workspace and skill registry.
