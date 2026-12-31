# Use your own backend

Everything an agent stores or runs goes through an interface. To use another cloud, a database you already have, or your own execution service, write that one part and pass it to [`Agent`](../guides/create-an-agent.md#choose-every-part-yourself). The rest stays as it is.

| Part | Interface | On the desktop | On AWS | Write your own |
|---|---|---|---|---|
| Workspace | `BaseWorkspace` | A folder | S3 | [Workspace](../guides/workspace.md#keep-files-somewhere-else) |
| Code execution | `BaseStatelessSandbox` and its factory | The system's sandbox | AgentCore | [Sandbox](../guides/sandbox.md#run-code-somewhere-else) |
| Python environment | `BasePythonEnv` | A `uv` environment | The interpreter's own | [Python environment](../guides/python-environment.md#use-another-environment) |
| Notebooks | `BaseNotebookManager` | Files in the workspace | | [Notebooks](../guides/notebooks.md#keep-notebooks-somewhere-else) |
| Conversations | LangGraph's `BaseCheckpointSaver` | SQLite | DynamoDB | [Saved conversations](../guides/saved-conversations.md#save-them-somewhere-else) |
| Memory of datasets | `BaseContextStore` | Files in the workspace | DynamoDB | [Memory](../guides/memory.md#keep-it-somewhere-else) |
| Skills | `BaseSkillStore` | Folders | S3 | [Skills](../guides/skills.md#keep-skills-somewhere-else) |
| MCP servers | `BaseMCPServerStore` | Your settings | S3 | [MCP servers](../guides/mcp-servers.md#provide-servers-from-your-own-store) |
| Background tasks | `BaseBackgroundTaskManager` | In the process | In the process | [Background tasks](../guides/background-tasks.md#keep-them-somewhere-else) |
| Their records | `BaseBackgroundTaskDetailsStore` | In memory | DynamoDB | [Background tasks](../guides/background-tasks.md#keep-them-somewhere-else) |
| Their updates | `BaseInbox` | A temporary folder | In memory | [Background tasks](../guides/background-tasks.md#keep-them-somewhere-else) |
| Agent messaging | `BaseCrossSessionCommunicationManager` | A temporary folder | | [Agent messaging](../guides/agent-messaging.md#connect-agents-on-several-machines) |
| Computer use | `BaseComputerUseManager` | Linux and macOS | | [Computer use](../guides/computer-use.md#support-another-system) |

An empty cell means that agents there don't have the feature. They work without it.

## Where to start

For a service that keeps nothing on its server, you need shared stores for five parts: the workspace, code execution, conversations, memory and task records. Skills can ship with your service, as folders.

- **An S3-compatible store,** such as MinIO, needs no new code: give `S3Workspace` and `S3SkillStore` a boto3 client with its `endpoint_url`.
- **Conversations** have ready-made LangGraph checkpointers for PostgreSQL, MongoDB, Redis and others.
- **The workspace and the sandbox go together.** The sandbox gets the workspace's reference, such as `s3://bucket/prefix/`, and must be able to open it.

## Keep tenants apart in your stores

An agent has the stores you give it, and doesn't filter what they return. If several tenants share a database, give each store its tenant when you create it, and use it in every key, as the AWS ones do.

Several copies of your service can write at once. Where two could change the same thing, check and write in one step.
