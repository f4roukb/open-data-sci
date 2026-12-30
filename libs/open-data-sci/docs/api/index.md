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

## Public API summary

All of the following are importable directly from `opendatasci`:

```python
from opendatasci import (
    create_desktop_agent,  # Factory: build a fully-wired desktop agent from a path
    Agent,  # The agent class itself, for wiring your own dependencies
    Invocation,  # One user message for agent.astream()
    OpenDataSciConfig,  # Configuration dataclass
    DesktopWorkspace,  # Filesystem-backed workspace
    AgentStreamEvent,  # Streaming event dataclass
    SandboxExecResult,  # Code execution result dataclass
    ChatTurnContext,  # Assembled per-turn context (compaction + summaries + ongoing turn messages)
)
```

## What is public

The public API is the names below, imported from the modules below. They keep their place: moving, renaming or removing one is a breaking change, announced as such in the changelog. Everything else is internal and may change in any release, including modules not listed (such as `opendatasci.sandbox.base`) and any whose name starts with an underscore.

Some need an [extra](../getting-started.md#extras): `create_desktop_agent` and the desktop sandbox, notebooks and saved conversations need `desktop`, the `aws` modules `aws`, `opendatasci.api.a2a` `a2a`, and each LLM provider its own.

| Module | Names |
|--------|-------|
| `opendatasci` | `Agent`, `Invocation`, `create_desktop_agent`, `ChatTurnContext`, `OpenDataSciConfig`, `SandboxExecResult`, `AgentStreamEvent`, `DesktopWorkspace` |
| `opendatasci.agents` | `Agent`, `ApprovalRequest`, `ConversationTurn`, `InputRequest`, `Invocation`, `Transcript`, `WorkerAgent`, `ask_user`, `pending_request` |
| `opendatasci.agents.desktop_sessions` | `DesktopConversation`, `list_desktop_conversations`, `open_desktop_checkpointer` |
| `opendatasci.api.a2a` | `agent_card`, `create_a2a_routes` |
| `opendatasci.aws_credentials` | `assume_role_session` |
| `opendatasci.communication` | `AgentInfo`, `AgentType`, `BaseCrossSessionCommunicationManager`, `InterAgentMessage`, `new_agent_id` |
| `opendatasci.communication.desktop` | `DesktopCrossSessionCommunicationManager`, `agent_messaging_dir` |
| `opendatasci.computer_use` | `App`, `AppNotFoundError`, `BaseComputerUseManager`, `ComputerUseError`, `LinuxComputerUseManager`, `MacOSComputerUseManager`, `Window`, `choose_app`, `create_computer_use_manager` |
| `opendatasci.configs` | `DesktopConfig`, `OpenDataSciConfig`, `OpenDataSciMode`, `OperatingSystem` |
| `opendatasci.context` | `BaseContextStore` |
| `opendatasci.context.aws` | `DynamoDBContextStore`, `create_table` |
| `opendatasci.context.desktop` | `DesktopContextStore` |
| `opendatasci.human_inputs` | `CommandImpactAssessment`, `BaseHumanApprovalManager`, `HumanApprovalManager` |
| `opendatasci.inboxes` | `BaseInbox`, `MemoryInbox` |
| `opendatasci.inboxes.desktop` | `DesktopInbox` |
| `opendatasci.integrations` | `BaseMCPServerStore`, `StaticMCPServerStore` |
| `opendatasci.integrations.aws` | `S3MCPServerStore` |
| `opendatasci.memory.chat_memory` | `ChatHistoryCompaction`, `ChatTurnContext`, `ChatTurnSummary` |
| `opendatasci.memory.messages` | `AgentMessage`, `AgentToAgentMessage`, `CompactionMessage`, `PlanMessage`, `SkillMessage`, `SummaryMessage`, `TaskMessage`, `ToolOutputMessage`, `UserMessage` |
| `opendatasci.models` | `Provider` |
| `opendatasci.notebooks` | `BaseNotebookManager`, `CellChangedError`, `NotebookChangedError` |
| `opendatasci.notebooks.desktop` | `DesktopIPythonNotebookManager` |
| `opendatasci.python_env` | `BasePythonEnv`, `PythonEnvSetupError`, `UntrustedRequirementError`, `trusted_packages`, `untrusted_requirements` |
| `opendatasci.python_env.desktop` | `DesktopPythonEnv`, `create_desktop_python_env` |
| `opendatasci.remote_notebooks` | `BaseRemoteNotebookManager`, `RemoteNotebook`, `RemoteRun`, `RemoteRunStatus`, `CellRecord`, `RemoteNotebookError` |
| `opendatasci.remote_notebooks.aws` | `SageMakerNotebookManager` |
| `opendatasci.sandbox` | `BaseStatefulSandbox`, `BaseStatelessSandbox`, `BaseStatelessSandboxFactory`, `SandboxExecResult`, `StatefulExecResult` |
| `opendatasci.sandbox.aws` | `AgentCoreSandbox`, `AgentCoreSandboxFactory` |
| `opendatasci.sandbox.desktop` | `DesktopIPythonSandbox`, `DesktopSandbox`, `DesktopSandboxFactory`, `DesktopSandboxPolicy` |
| `opendatasci.skills` | `BaseSkillStore`, `Skill`, `SkillFile` |
| `opendatasci.skills.aws` | `S3SkillStore` |
| `opendatasci.skills.desktop` | `DesktopSkillStore` |
| `opendatasci.streaming` | `AgentStreamEvent`, `ApprovalRequiredEvent`, `BaseAgentStreamEvent`, `ErrorEvent`, `InputRequiredEvent`, `ReasoningEvent`, `ResponseEvent`, `SubagentEvent`, `TaskDoneEvent`, `TokenEvent`, `ToolCallEvent`, `ToolCommunicationEvent`, `ToolResultEvent`, `UsageEvent`, `AgentTurnStreamProcessor` |
| `opendatasci.tasks` | `BaseBackgroundTaskManager`, `BackgroundTaskRecord`, `BackgroundTaskStatus`, `BackgroundTaskUpdate`, `BackgroundTaskUpdateEvent`, `BackgroundTaskUpdateKind`, `RunMode` |
| `opendatasci.tasks.aws` | `DynamoDBBackgroundTaskDetailsStore`, `create_table` |
| `opendatasci.tasks.desktop` | `DesktopBackgroundTaskDetailsStore`, `worker_outputs_dir` |
| `opendatasci.tasks.manager` | `BackgroundTaskManager` |
| `opendatasci.tools` | `AgentMode`, `MCPAudience`, `MCPServerSpec`, `MCPTransport`, `ToolOutput`, `ToolOutputQueue`, `desktop_tool_outputs_inbox` |
| `opendatasci.workspace` | `BaseWorkspace`, `WorkspaceConflictError`, `WorkspaceFile` |
| `opendatasci.workspace.aws` | `S3Workspace` |
| `opendatasci.workspace.desktop` | `DesktopWorkspace` |

## Pages

| Page | What it covers |
|------|---------------|
| [create_desktop_agent](open_data_sci.md) | `create_desktop_agent()` — the recommended way to build an agent on the desktop |
| [Agent](agent.md) | Full agent class: `astream`, `rewind_turn`, `compact_chat_history`, interrupts, `WorkerAgent`, … |
| [OpenDataSciConfig](config.md) | All configuration fields and environment variable mappings |
| [Memory](memory.md) | `ChatTurnContext`, `ChatTurnSummary`, `ChatHistoryCompaction`, message provenance tagging |
| [Workspace](workbench.md) | `BaseWorkspace`, `DesktopWorkspace` |
| [Skills](skills.md) | `Skill`, `SkillFile`, `BaseSkillStore`, `DesktopSkillStore` |
| [Sandbox & Execution](session.md) | `BaseStatelessSandbox`, `SandboxExecResult`, shell commands, `BaseStatefulSandbox`, `BaseNotebookManager` and the notebook tools |
| [Background Tasks](tasks.md) | `BaseBackgroundTaskManager`, `BackgroundTaskManager`, `BaseBackgroundTaskDetailsStore`, `DesktopBackgroundTaskDetailsStore`, `BackgroundTaskRecord`, `BackgroundTaskStatus` — the data model behind background-scheduled worker subtasks |
| [Agent Messaging](communication.md) | `BaseCrossSessionCommunicationManager`, `DesktopCrossSessionCommunicationManager`, `AgentInfo`, `AgentType`, `InterAgentMessage`, `new_agent_id` — how agents and workers in a workspace find and message each other |
| [Computer Use](computer_use.md) | `BaseComputerUseManager`, `LinuxComputerUseManager`, `MacOSComputerUseManager`, `create_computer_use_manager`, the computer-use tools and `ToolOutputQueue`: opening the workspace's files in the user's apps and taking screenshots |
| [Python Environment](python_env.md) | `BasePythonEnv`, `DesktopPythonEnv`, `create_desktop_python_env`, `trusted_packages` — the desktop environment the agent's code runs in and installs into |
| [Serving over A2A](a2a.md) | `create_a2a_routes`, `agent_card` — serve an agent to other agents over the A2A protocol |
| [Deploying on AWS](cloud.md) | S3, DynamoDB and Bedrock AgentCore implementations for a stateless, multi-tenant service |
| [Remote notebooks](remote_notebooks.md) | The notebooks of a SageMaker Unified Studio project |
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
| Background tasks | Running and tracking background tasks | `BaseBackgroundTaskManager` | `BackgroundTaskManager` (in-process async tasks) | `BackgroundTaskManager` (in-process async tasks) | Celery + Valkey | Celery + SQS |
| Background task details | The tasks' records, activity, monitors and updates | `BaseBackgroundTaskDetailsStore` | `DesktopBackgroundTaskDetailsStore` (in memory) | `DynamoDBBackgroundTaskDetailsStore` (DynamoDB) | | |
| Skill store | Skill folders shared across an agent fleet | `BaseSkillStore` | Skill folders on disk | `S3SkillStore` (S3) | Object store (e.g., Ceph, MinIO) | GCS or Azure Blob Storage |
| MCP servers | The MCP servers whose tools the agent discovers every turn | `BaseMCPServerStore` | `StaticMCPServerStore` (config, or the TUI's `mcp.json`) | `S3MCPServerStore` (S3) | | |
| Computer use | Opening the workspace's files in the user's apps and taking screenshots | `BaseComputerUseManager` | `LinuxComputerUseManager` (freedesktop, xdg-desktop-portal), `MacOSComputerUseManager` | | | |
| Agent messaging | Agents and workers in a workspace finding and messaging each other | `BaseCrossSessionCommunicationManager` | Files in the temp directory | | Valkey | SQS |
| Human approval channel | Collecting the user's approve/reject decision for guarded actions (`ask_for_command_approval`, `ask_for_approval`) | `BaseHumanApprovalManager` | TUI prompt | A2A `input-required` (`opendatasci.api.a2a`) | | |

The desktop implementations are the defaults; the AWS ones make a stateless, multi-tenant service — see [Deploying on AWS](cloud.md). Each implementation is independent, so a deployment can mix them per dependency. The last two columns are routes to other providers and stacks; where it fits, the same technology carries across rows instead of pulling in something new per dependency: MongoDB covers both project memory and checkpoints, Valkey covers both the task queue and agent messaging, and the same object store covers both workspace and skill registry.
