# Changelog

All notable changes to OpenDataSci will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- TUI: with tool calls hidden (the default), the agent's updates look like its other messages from the start, instead of like a running tool call. The live line below them names the running step.

## [0.4.0] - 2026-12-30

### Added

- Deep learning on more GPUs: PyTorch uses Apple Silicon GPUs from inside the sandbox on macOS, and JAX uses NVIDIA GPUs on Linux and WSL2 (it ran on CPU). An environment built before this needs recreating for JAX.
- NPUs: with deep learning on, the agent can run trained models on Apple's Neural Engine (ONNX Runtime) and Intel NPUs (OpenVINO), libraries it installs when needed. Not yet tested on a real NPU.
- The `deep-learning` skill picks the framework for the machine's GPU, and covers PyTorch (Macs included) and running models on an NPU.
- `OpenDataSciConfig.mode` (`desktop`, the default, or `cloud`) and `OpenDataSciConfig.operating_system` (an `OperatingSystem`, `None` in cloud mode).
- Windows support, **without a sandbox**: the agent's code runs as you, through Git Bash. Use WSL2 to run it in the sandbox ([details](libs/open-data-sci/docs/getting-started.md#windows)).
- Claude Opus 5.6 and Sonnet 5.6 on Anthropic and AWS Bedrock. `/config` and the startup wizard offer them, Opus 5.5 and Sonnet 5.5 along with the defaults. Opus 5.6 requires 30-day data retention: under zero data retention, use `claude-opus-5-5`.
- Copy and paste work in terminals that ignore the terminal's way of copying (GNOME's, built on VTE): copying also goes through the desktop's clipboard tool (`wl-copy`, `xclip` or `pbcopy`) and says "Copied", and Ctrl+V pastes from the system clipboard instead of only what was copied in OpenDataSci. When the tool is missing, the setup installs it (`wl-clipboard` on Wayland, `xclip` on X11) along with the rest, as a step you can skip; it never opens the setup by itself.
- AutoML: the agent may install FLAML and statsforecast once you approve them, the `python-environment` skill documents them with their docs, and the `machine-learning` skill covers when to run a search, running it, validating it without leakage and checking what it found.
- The startup wizard asks for the server URL when you pick an OpenAI-compatible server or Ollama, starting at the server's usual localhost address and refusing anything that isn't an `http(s)://` URL. `/config` → Providers shows the same Server URL under each of the two providers, in place of the separate "Local / self-hosted" section.
- For an OpenAI-compatible server, the startup wizard also asks for an optional API key (`llm_server_api_key`, `OPENDATASCI_LLM_SERVER_API_KEY`), then offers the models the server lists at `/v1/models`. When the server can't list them, the wizard and `/config` say why (nothing answers at the URL, the API key was refused, …) and take a typed name. `/config` offers the same list.
- Inboxes (`opendatasci.inboxes`): `BaseInbox[T]`, where messages for one reader wait until read, `MemoryInbox` and `DesktopInbox` (one file per message, deleted when read). Background task managers take an `updates_inbox`, and `ToolOutputQueue` an inbox; on the desktop both are kept in the session's temp folder (`inbox/task_updates/`, `inbox/tool_outputs/<agent_id>/`), so they outlive the agent and the process.
- `query_database` tool: on the desktop, the agent queries your PostgreSQL and MySQL databases (`desktop.database_connections`, name → URL) through DuckDB, outside the sandbox and over a read-only connection, and gets results as Parquet in the workspace; it never sees the credentials.
- Managed `uv` Python environment for desktop runs, built on first launch with the core data science stack and optional deep-learning frameworks (`desktop.deep_learning` config, off by default).
- `desktop.gpu_access` (`OPENDATASCI_GPU_ACCESS`, `/config` → Sandbox → GPU access), on by default: whether sandboxed code can use the machine's GPU or NPU, on Linux and macOS.
- The agent may, once you approve it, install [Falcata](https://mechafauna.ai/blog/falcata-1.4.0) (gradient boosting on NVIDIA GPUs, Linux x86_64), and the `python-environment` skill documents it.
- `install_from_pypi` tool to add packages: a short list of everyday ones (LightGBM, MLflow, Streamlit, ...) at once, and any other once you approve it, at the exact version shown along with how many critical and high vulnerabilities are known in it. The preinstalled libraries keep their versions. Also a `python-environment` skill (desktop only) describing the environment.
- `view_image` tool: on the desktop, the agent looks at image files, such as the charts it makes. A model that can't view images is told so and carries on.
- `read_file`, `edit_file` and `write_file` tools, which refuse to overwrite changes the agent hasn't read.
- Agents in the same workspace can find and message each other with `list_agents` and `message_agent`, and workers can too.
- AWS backends for stateless, multi-tenant deployments (`aws` extra): S3 workspace, skill store and MCP server store, DynamoDB context and background tasks, and an AgentCore sandbox.
- `assume_role_session` runs the AWS sandbox and stores with a tenant's own IAM role.
- Serve an agent over the A2A protocol (`opendatasci.api.a2a`, `a2a` extra).
- The agent can write and improve skills under `.opendatasci/skills/`.
- Skills can be limited to some modes with `app-modes: desktop` in their metadata.
- Workers can search and list the workspace's files and list the Python packages they have, and on the desktop search the web and fetch URLs.
- When an MCP server can't be reached, the terminal app shows a notification, and another once it is back, and the agent says the server is unavailable instead of not knowing about it. With the SDK, see `agent.unreachable_mcp_servers`.
- Local MCP servers, run by a `command` (`npx`, `uvx`, …): in `mcp.json`, `/config`, a `--config` file or `MCPServerSpec`. They run as you, outside the sandbox, so environment variables, `.env` and a cloud tenant's `mcp.json` can't add one ([details](libs/open-data-sci/README.md#local-servers)).
- `available_to` says who gets an MCP server's tools: `agent` (the default), `workers` or `all`, in `mcp.json`, `MCPServerSpec` or `/config`.
- MCP servers can be limited to some agentic modes with `modes`, a list of `execution`, `plan`, `self_review`, `notebook` and `computer_use` (all of them by default), in `mcp.json`, `MCPServerSpec` or the TUI's `/config` → Integrations → MCP Servers, where selecting a server now opens its modes and Remove.
- Model API rejections and refusals are logged at ERROR level.
- Local models: Qwen 3.5 up to Qwen 4 on `ollama` and `openai_compatible_server`.
- Most settings are now editable in `/config`, including API keys and provider settings.
- The TUI shows only what the agent says it is doing, not each tool call; turn tool calls back on in `/config` > Display > Tool calls. Tools ask for updates that follow on from the previous ones.
- In the TUI, text you select with the mouse is copied to the clipboard when you release the button.
- In the TUI, file and folder paths in the agent's messages are links: clicking one shows it in your file manager, with the file selected.
- `Agent.is_approval_required()` tells whether the pending request is an approval.
- Set each built-in tool to Default, On or Off in `/config` > Tools (`disabled_tools`, `enabled_tools`); each tool's page shows what it does. The list shows the tools of the running agent.
- `/config` edits settings in place: Enter flips an on/off setting, and a typed value is edited in its row (Enter sets it, Escape keeps the original). Leaving with changes asks to save, discard or keep editing.
- Notebook mode (desktop): `switch_mode(mode="notebook")` has the agent write and run `.ipynb` notebooks in `opendatasci/notebooks/`, cell by cell, each in its own sandboxed IPython kernel, with the `list_notebooks`, `grep_notebook`, `read_notebook`, `read_notebook_cell`, `edit_notebook_cell`, `modify_notebook_cell_type`, `delete_notebook_cell`, `move_notebook_cell`, `clear_notebook_outputs`, `execute_notebook_cell`, `interrupt_notebook_kernel` and `restart_notebook_kernel` tools; as with `execute`, running a cell asks for approval only when the model requests it, and deleting a cell asks unless the model judges that the user asked for it. `BaseHumanApprovalManager.ask_for_approval` asks to approve an action the caller describes itself. The pause payloads are the `ApprovalRequest` and `InputRequest` models (`opendatasci.agents.interrupts`), stored as plain JSON. `Agent(notebook_manager=...)` with `BaseNotebookManager` / `DesktopIPythonNotebookManager`. `nbformat` is a new dependency.
- Notebooks changed by the user or another agent while the agent works on them keep their changes: saves are conditional and made again on the newer version, and the agent can replace, delete or run a cell only as it last read or wrote it.
- `desktop.notebook_cell_timeout` (`OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT`, "Notebook cell timeout" in `/config` under Sandbox) sets how long a notebook cell may run before it is interrupted, separately from `execute`'s commands.
- Computer use mode (desktop, macOS and Linux): `switch_mode(mode="computer_use")` lets the agent open a workspace file or folder on your screen in the app it names (`open_file_on_screen`, e.g. a notebook in VS Code), list your windows (`list_desktop_windows`, macOS) and take screenshots it then sees (`take_screenshot`). Opening an app and taking a screenshot ask for approval unless the model judges that you asked for them. `Agent(computer_use_manager=...)` with `BaseComputerUseManager`, `LinuxComputerUseManager`, `MacOSComputerUseManager` and `create_computer_use_manager` (`opendatasci.computer_use`). Tools can leave messages for the model after their step in a `ToolOutputQueue` (`ToolOutputMessage`, origin `tool`).
- `/when-done <message>` in the TUI sends a message only once the agent has given its final answer, after anything else queued. `/compact <instructions>` says what the summary must keep (`Agent.compact_chat_history(instructions=...)`). Both show a hint of what to type after them.
- The system prompt describes what each mode is for and what it lets the agent do, so the agent picks the right one.
- `BaseStatefulSandbox` keeps variables between calls and returns nbformat outputs; `DesktopIPythonSandbox` runs IPython in the desktop sandbox. The agent's environment now includes `ipython`.
- Desktop sandboxed code reaches the domains in `desktop.sandbox_allowed_domains` (GitHub, Hugging Face, arXiv and Yahoo Finance by default), and the agent can ask you for more with `execute`'s `network_domains`, for the rest of the session. Results list the hosts a run was blocked from (`SandboxExecResult.blocked_domains`). Sandboxes opt in with `controls_network`, `disallowed_domains()` and `allow_domains()`; `allowed_domains` on `DesktopSandbox`, `DesktopSandboxFactory`, `DesktopIPythonSandbox` and `DesktopIPythonNotebookManager`.
- `execute(..., serve_port=N)` starts a server (Streamlit, Dash, ...) you open at `http://127.0.0.1:N`; `execute_command(..., expose_port=N)` where `can_expose_ports`.
- `/resume` in the TUI carries on an earlier conversation in the workspace, even one waiting on your answer: desktop conversations are saved to SQLite in the session's temp folder (`opendatasci.agents.desktop_sessions`), and `Agent.get_transcript()` shows them again.
- `Agent(durability=...)` sets when a turn saves its state (LangGraph's `"async"` by default, `"exit"` on the desktop), and `Agent` takes a checkpointer that must be opened as an async context manager.
- `OpenDataSciConfig.updated(changes)` returns a validated copy with some fields changed.
- `fetch_url_credentials` (host → `Authorization` header) lets `fetch_url` call APIs as you, without the agent or the sandbox seeing the credentials.
- The public API is declared: the modules and names listed in the [API reference](libs/open-data-sci/docs/api/index.md#what-is-public), each in its module's `__all__`. `opendatasci.agents`, `notebooks`, `python_env`, `tasks` and `tools` export more names, so nothing has to be imported from internal modules such as `opendatasci.sandbox.base`. `_tui` is private: the `OpenDataSciTuiService` page is gone from the docs.
- Sandboxed code keeps caches (models, pip, Matplotlib) in `~/.opendatasci/cache` across sessions, and git commits as you with only your name and email.

### Changed

- **BREAKING:** built-in skills: `competitive-data-science` is now `data-science-competitions`, `paperswithcode-com` is `paperswithcode-co` (the site closed; Hugging Face runs its successor there), and `automl` is part of `machine-learning`. Custom skills that override one of these need the new name.
- **BREAKING:** in cloud mode, the built-in skills are `data-science`, `machine-learning` and `quantitative-analysis`; the others are only available on the desktop.
- The built-in skills are reviewed and updated: more on study design, experiments, backtesting, risk, splitting and calibration; working API addresses for arXiv, Kaggle, Hugging Face and Papers with Code; how to choose models and datasets on Hugging Face; and corrected JAX, Flax and Optax guidance.
- **BREAKING:** the desktop's own classes and functions need the operating system, `operating_system=config.operating_system`: `DesktopSandboxFactory`, `DesktopSandbox`, `DesktopSandboxPolicy`, `DesktopIPythonSandbox`, `DesktopIPythonNotebookManager`, `DesktopPythonEnv` and `create_desktop_python_env`. `create_desktop_agent()` passes it for you.
- **BREAKING:** classes take what they use instead of the whole config. `HumanApprovalManager(llm)` takes the model that assesses commands (the secondary one), and `WorkerAgent` takes `llm`, `provider` and `disabled_tools`. Workers share the agent's model instead of each creating its own.
- **BREAKING:** an OpenAI-compatible server no longer gets `openai_api_key` (`OPENAI_API_KEY`): it gets `llm_server_api_key` (`OPENDATASCI_LLM_SERVER_API_KEY`), so your OpenAI key is never sent to a self-hosted server. If your server needs a key, set the new one.
- **BREAKING:** `BaseBackgroundTaskManager` is now only the interface. The one implementation, `BackgroundTaskManager` (`opendatasci.tasks`), is the same on the desktop and in the cloud: it runs tasks in-process and keeps their records, monitors and updates in the `BaseBackgroundTaskDetailsStore` it is given, beside its `updates_inbox`. `DesktopBackgroundTaskManager(output_root=...)` becomes `BackgroundTaskManager(DesktopBackgroundTaskDetailsStore(output_root=...))`, and `DynamoDBBackgroundTaskManager(...)` becomes `BackgroundTaskManager(DynamoDBBackgroundTaskDetailsStore(...))`, with the same arguments but `updates_inbox`, which goes to the manager.
- **BREAKING:** `BaseBackgroundTaskManager.has_task_updates()` is async.
- Each desktop session keeps its temporary data in its own folder, `<tmp>/opendatasci-<uid>/sessions/<session_id>/`, which any process carrying the session on uses too, so `/resume` no longer copies the conversation (`import_desktop_conversation()` is gone, **BREAKING**). Session IDs of a local workspace must be plain names (letters, digits, `_`, `-`). What sessions share, agent messaging, moved to `<tmp>/opendatasci-<uid>/cross_session/messaging/`. Sandboxed code can't read the other sessions' folders that exist when a command starts.
- `disabled_tools` now applies to workers too.
- A skill the agent loads is a `SkillMessage` in the conversation, after the step that loaded it, rather than part of the system prompt, so loading one mid-turn keeps the prompt cache. Turn summaries past 10 are dropped 5 at a time rather than one a turn, for the same reason. **BREAKING:** `create_agent_tools`, `create_skill_tools` and `create_mode_tools` take a `ToolOutputQueue`; with `Agent(tools=...)`, pass the agent the same one (`Agent(tool_outputs=...)`). `SystemContextBuilder.build` no longer takes skills, and `skill_system_messages` is gone.
- Every API that can wait on storage, a process or the network is now async, and the implementations no longer block the event loop: the agent reads and writes its checkpoints only asynchronously, which an async checkpointer such as DynamoDB needs, and desktop file access runs off the loop. **BREAKING:** await `Agent.is_user_input_required()` and `Agent.is_approval_required()` (and `OpenDataSciTuiService.is_user_input_required()`); implementations of `BaseCrossSessionCommunicationManager.has_messages`, `BasePythonEnv.is_ready` and `BasePythonEnv.installed_packages`, and `BaseNotebookManager._new_kernel`, are now `async def`. `ToolOutputQueue.put` and `pull` are async.
- Default models moved to the latest generation (Claude Opus 5.6 and Haiku 5.5, `gpt-6.2-sol`, `gemini-4-hydrogen`), and `autocompaction_threshold` is now `250000`.
- Claude models always use adaptive thinking at `medium` effort, and Claude reasoning text is no longer returned.
- Azure OpenAI uses the v1 API, and service-principal auth now works.
- Skills follow the open [Agent Skills](https://agentskills.io/specification) format. **BREAKING:** convert custom skills to `<name>/SKILL.md` folders; `BaseSkillStore` is now async.
- Dataset profiles and notes are stored as [Open Knowledge Format](https://github.com/open-knowledge-format/open-knowledge-format) files in `.opendatasci/knowledge/`. **BREAKING:** move old files by hand; `save_dataset_profile` takes the dataset path first.
- Code the agent runs can no longer write to `.opendatasci/`; keep outputs in `opendatasci/artifacts/` (`artifacts_directory` replaces `opendatasci_directory`).
- Temporary data now lives in the system temp directory, in a folder per tenant and session that only the user can read. No session's tools or sandboxed code can read another's folder. On macOS, code already running when another session starts is not blocked from that new session's folder. **BREAKING:** `BaseStatelessSandboxFactory.create` takes `session_temp_dir`, `create_execution_mode_tools` and `create_task_tools` require it, and `worker_outputs_dir` takes the tenant and session IDs.
- **BREAKING:** environment variables are `OPENDATASCI_` and the setting's name, so they can't clash with the host app's: `PROVIDER` → `OPENDATASCI_PROVIDER`, `MODEL` → `OPENDATASCI_MODEL`, `NAME` → `OPENDATASCI_NAME`, and so on. Three also change name: `REGION` → `OPENDATASCI_AWS_REGION`, `CODE_EXEC_TIMEOUT` → `OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT`, `NOTEBOOK_CELL_TIMEOUT` → `OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT`. The old names are no longer read. Providers' own names (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, `GOOGLE_CLOUD_*`, `AZURE_OPENAI_*`) stay.
- **BREAKING:** `OpenDataSciConfig` keeps API keys and the values of `desktop.database_connections` and `fetch_url_credentials` as `SecretStr`: read them with `get_secret_value()`. You still give them as plain strings.
- **BREAKING:** `OpenDataSciConfig` refuses unknown arguments and unknown `OPENDATASCI_` names in `.env`; `from_yaml` warns about unknown keys.
- **BREAKING:** `secondary_provider` defaults to `provider` instead of Anthropic.
- **BREAKING:** AWS Bedrock requires `aws_region` (`OPENDATASCI_AWS_REGION`), which no longer defaults to `us-east-1`, so data is never sent to the US unasked. The startup wizard asks for the US or the EU. In an EU region the default models are `eu.anthropic.claude-opus-5-5` and `eu.anthropic.claude-haiku-5-5` (Bedrock has no EU profile for Opus 5.6 and Sonnet 5.6), and the pickers offer only `eu.` models. Changing the region in `/config` switches the models with it.
- **BREAKING:** a stream event's `type` is a field, no longer a class attribute (`TokenEvent.type`); `event.type` works as before.
- **BREAKING:** `ToolCallEvent.args` holds the tool's arguments as a dict, replacing the text in `content`. `SubagentEvent.event_type` is `task_started`, `task_tool_call` or `task_tool_result`: `task_finished` is gone, as `TaskDoneEvent` already tells when a worker ends.
- The host no longer installs the data science libraries; the agent's environment provides them.
- `list_python_packages` is cloud-only and reports what the sandbox has, and `profile_dataset` is desktop-only.
- `fetch_url` saves what it fetches to a session temp file, streamed, and returns its path instead of the content; `read_file` reads it by that path. **BREAKING:** `create_web_tools(results_dir, credentials=...)`, and `web_search` and `fetch_url` are offered only for a workspace with a `local_directory`, not in the cloud.
- `create_desktop_agent()` saves the conversation to disk when a turn ends or pauses, instead of keeping it in memory.
- `/compact` shows an animated "Compacting..." while it runs, and queued messages are grey instead of the yellow used for questions and approvals.
- Python code and shell commands in the desktop sandbox follow the same rules. Both can write to `/tmp`, but not to OpenDataSci's own folder there, and `$TMPDIR` is a folder deleted with the sandbox. The `github-com` skill uses `git` and GitHub's API instead of the `gh` CLI, which is no longer needed. **BREAKING:** custom sandboxes' `execute_command` takes `expose_port`.
- All dependencies raised to their latest releases.
- While the agent works, the TUI always has one live line saying what it is doing (thinking, writing, or the running step) and for how long; the time spent waiting for you no longer counts. With tool calls shown, a failed step has a line of its own and the agent's update stays.
- A message you are typing when the agent asks a question is queued instead of being taken as the answer.
- Approvals in the TUI show the command, preselect No, and leave the keyboard to a message you are typing (Tab goes to the approval).
- Stopping the agent keeps the interrupted turn in its memory instead of removing it, so you can carry on from there. Messages you had queued are then sent at once.
- Messages sent in the TUI while the agent starts, waits for an approval or runs `/compact` are queued and sent after; those sent while it works reach it at its next step instead of after its answer (`pull_user_messages` of `Agent` and `create_desktop_agent`). `/compact` can be stopped, says when it fails, and no longer blocks typing.
- The TUI's first-launch wizard asks for everything first (theme, models, credentials, deep learning), says briefly what happens next, and installs and saves nothing until you begin setup. Shift+Tab or Escape goes back a step, and Ctrl+D quits without changes. The system packages and the Python environment can no longer be skipped. Before installing, setup says when another package manager (such as automatic updates) is running, and `apt-get` now waits up to 10 minutes for it instead of failing.
- **BREAKING:** `Local*` classes renamed to `Desktop*` (`LocalWorkspace` → `DesktopWorkspace`, and the others); `local_code_exec_timeout` → `desktop.code_exec_timeout`.
- **BREAKING:** `create_agent()` → `create_desktop_agent()`, and `Agent` now requires `session_id`, `context_store`, `skill_store`, `background_task_manager`, `sandbox_factory` and `checkpointer`.
- **BREAKING:** `Agent` requires `tenant_id`, and checkpoint keys start with it; old persistent checkpoints are not found.
- **BREAKING:** MCP servers come from `Agent(mcp_server_store=...)` instead of `config.mcp_servers`, which is now `config.desktop.mcp_servers` and for `create_desktop_agent()` only.
- **BREAKING:** `runs_locally` / `RUNS_LOCALLY` is gone; the `[deep-learning]` extra is gone (use `desktop.deep_learning` config).
- **BREAKING:** the `[finance]` extra is gone; the agent installs `yfinance` into its Python environment when it needs it.
- **BREAKING:** `pip install open-data-sci` installs the terminal app, the desktop agent, and OpenAI and OpenAI-compatible servers; every other LLM provider is now an extra. New extras: `anthropic`, `gemini`, `azure`, `ollama` and `a2a`, beside `aws` and `gcp`. Without its extra, a provider stops with the command that installs it; a missing provider is now an `ImportError`, no longer a `ValueError`. The `dev` extra is gone: use the `dev` dependency group.
- **BREAKING:** the settings of the desktop agent only are in a `desktop` section of `OpenDataSciConfig` (`DesktopConfig`) and of YAML config files: `mcp_servers`, `database_connections`, `deep_learning`, `sandbox_allowed_domains`, `code_exec_timeout` and `notebook_cell_timeout`. A name left at the top level is an error saying where it went. Environment variables and the TUI's own files keep their names.
- **BREAKING:** `BackgroundTaskManagerBase` → `BaseBackgroundTaskManager` and `HumanApprovalBaseManager` → `BaseHumanApprovalManager`, named like the other base classes.
- `worker_timeout_seconds` applies to each worker: one that is too slow is stopped and reported, and the results of the others are kept.
- **BREAKING:** `/reset` and Ctrl+R merged into `/clear` (Ctrl+L).
- **BREAKING:** sandbox methods renamed: `execute()` → `execute_python()`, `execute_cli()` → `execute_command()`.
- **BREAKING:** sandbox classes renamed: `BaseSandbox` → `BaseStatelessSandbox`, `BaseSandboxFactory` → `BaseStatelessSandboxFactory`, `SRTSandbox` → `DesktopSandbox` and `SRTSandboxFactory` → `DesktopSandboxFactory`, now in `opendatasci.sandbox.desktop`.
- **BREAKING:** backend modules are named after their platform: the desktop ones moved from `local` (and `sandbox.srt`) to `desktop` (`opendatasci.workspace.desktop`, `opendatasci.skills.desktop`, `opendatasci.tasks.desktop`, `opendatasci.context.desktop`, `opendatasci.sandbox.desktop`), and the AWS ones live in `aws` modules.
- **BREAKING:** tools renamed: `switch_agentic_mode` → `switch_mode`, `list_python_libs` → `list_python_packages`; the `verify_python_code` tool is gone.
- **BREAKING:** `execute_python_code` and `execute_cli_command` merged into one `execute` tool that runs any shell command, Python included (`python3 -c ...`); the command allowlist (`validate_cli_command`) is gone, as the sandbox already limits what commands can reach. `create_cli_tools()` is gone, `create_coding_tools()` takes the `approval_manager`, and custom sandboxes need `platform` and `execute_command(command, on_stdout_line)`.
- **BREAKING:** custom `BaseWorkspace`, `BaseStatelessSandboxFactory`, `BaseContextStore`, `BaseCrossSessionCommunicationManager`, `BaseBackgroundTaskManager` and `BaseHumanApprovalManager` subclasses need updating (new methods, async APIs, `create(workspace=...)`, `ask_for_approval()`).
- **BREAKING:** `list_agents` returns JSON, and `agent_id` is now an `Agent` and `WorkerAgent` argument.
- **BREAKING:** desktop-only tools follow `BaseWorkspace.local_directory`; `create_execution_mode_tools()` is now `create_agent_tools()` and requires `background_task_manager`.
- **BREAKING:** `AgentState.mode` (an `AgentMode`) replaces the `is_plan_mode` and `is_self_review_mode` flags.
- The secondary model may answer with up to 4000 tokens on every provider (1000 before, except on Claude), and OpenAI's reasons at medium effort, as the primary one does.
- `load_skill` confirmations name the skill, and `opendatasci.__version__` and `--version` come from the installed package.

### Fixed

- `ToolResultEvent.is_error` is true when a tool's work failed (a command or notebook cell, a file that can't be read, a request, an installation, ...), not only when the tool itself crashed.
- `/resume` lists a compacted conversation by its first message, instead of "(compacted)".
- When the agent starts several tools at once and more than one needs your approval, each answer now goes to the action it was shown for, and the other tools don't run again. Before, an answer could reach another of these actions, and finished tools ran again after each answer.
- TUI: above 150k tokens of context, a warning takes the place of the tips and suggests `/compact` or `/clear`. The status bar no longer shows how much of the context was cached, nor the "Sciencing for…" timer: the live line says what the agent is doing and for how long.
- A message, skill or screenshot reaching the agent during a turn no longer makes it skip compacting a too long turn at that step.
- TUI: an answered approval shrinks to the command and "✓ Approved" or "✗ Declined", and the header counts the background tasks running.
- `/resume` also shows the agent's updates of an unfinished turn (`Transcript`'s last `agent_response`), and "Waiting for you" when it is paused on you.
- Quitting while the agent works keeps the unfinished turn, so `/resume` shows it; it used to be lost. Checkpointers can register the types a conversation contains (`opendatasci.agents.states.STATE_TYPES`), as the desktop one does, since LangGraph will refuse to load unregistered ones.
- TUI: workers started in the background are no longer shown as done as soon as they start, the live line says why the agent starts working by itself (background work, or a message from another agent), and an overloaded provider or a rate limit is explained, with what to do next.
- The agent's messages no longer include raw JSON such as `{"description": …, "has_negative_impact": …}`: what the secondary model writes for OpenDataSci itself (command assessments, conversation summaries) stays out of the agent's stream.
- The message box wraps long text and grows to show it, up to half the screen, instead of scrolling it sideways. Up and Down move through the wrapped text before browsing the history.
- Sandboxed code can run the managed Python environment when OpenDataSci itself runs on another Python than the one the environment was created from, or on one `uv` installed.
- An agent whose workspace isn't on this machine (the cloud) no longer leaves an empty temp folder on it for each session.
- Switching provider in `/config` asks for an API key only where one is needed: not for an OpenAI-compatible server, nor for Azure with a service principal.
- The agent only sees, and only hears of, the modes it can use: a mode's exit tool shows only in that mode, and a resumed conversation leaves a mode the agent no longer has.
- Turns started by another agent's message are summarised in the chat history instead of being lost from it.
- Stream events keep their `type` when serialised, so a frontend can tell them apart.
- API keys, `database_connections` and `fetch_url_credentials` no longer show in `repr(OpenDataSciConfig(...))` or its `model_dump()`, and MCP servers' headers no longer show in the `repr`.
- The TUI checks settings as the configuration does: an invalid saved or chosen value is refused, and a new provider without a chosen model gets that provider's default.
- Esc and Ctrl+C in the TUI also stop turns started by a finished background task or another agent's message, and wait for the stopped turn to end.
- A TUI `--config` file now takes precedence over the settings saved from `/config` and the setup wizard, as documented; saved settings fill in only what the file leaves unset.
- The TUI now uses a `--config` file's `mcp_servers` too, alongside `~/.opendatasci/integrations/mcp.json`, which wins for a server in both.
- `web_search` failed with "DDGS object has no attribute atext": it now uses the `ddgs` package, whose results match the query (its predecessor's often didn't), and the same search can run twice.
- When a request is longer than the model's context, the agent compacts the turn and tries again, as often as it takes, instead of failing at every message until `/clear`. This happened on models with less context than `autocompaction_threshold`, such as most local ones. A turn's compaction is now also reused by its next calls instead of being made again each time.
- `query_database` reads the SQL with a parser (`sqlglot`, a new dependency) and refuses scripts and statements that change the database (`DELETE`, `DROP`, …), which could commit by themselves; the agent is told what isn't allowed. Colons and percent signs in the SQL are no longer read as parameters.
- The agent is told the path of a SQLite or DuckDB file given as a database connection.
- `/config` says why changes could not be saved and keeps them unsaved, to fix or discard. It applies all the changes or none, and picking the current provider again keeps its model.
- OpenDataSci no longer leaves processes running after it ends (`socat`, and the sandboxed command under way when its terminal was closed), and a script using it stops on Ctrl+C and SIGTERM.
- `mktemp` and `$TMPDIR` work in sandboxed commands.
- `@file` works for names with spaces: `@"my file.csv"`, which Tab completion writes for you.
- The setup wizard proposes your main provider for small tasks too, and says so right away when a provider needs an extra that isn't installed.
- A `--config` file that is missing or has mistakes, or an unknown setting in `.env`, stops the TUI with one line instead of a traceback.
- The agent is told that its other commands may not reach a server it started for you, so it no longer takes it for down.
- One skill that can't be read (not UTF-8, or an unknown `app-modes`) no longer hides every other skill: it is left out, with a warning in the log.
- An MCP server in YAML or the SDK accepts `type`, as in `mcp.json`, for `transport`, and refuses a setting it doesn't know: `type: sse` was ignored and the server failed to connect.
- `profile_dataset` returns and saves its card as Markdown, not as one quoted line, and says plainly why a file can't be read. It finds a text file's separator (`,` `;` tab `|`), decimal comma and encoding, profiles every sheet of an Excel file and names those it couldn't, and handles nested JSON and Parquet values. Datasets profiled by 0.3.0 or earlier are profiled again.
- `/config` refuses a custom skills folder that doesn't exist.
- Adding an MCP server with a header by hand in `/config` no longer crashes.
- An agent that can't start closes what it opened, so the error is no longer buried under an unrelated traceback.
- A served port is free again as soon as its server is stopped.
- An unreachable model server of your own is named in the error, with what to check, instead of advice about your internet connection and API key. The warning for an unreachable MCP server says why.
- `sandbox_allowed_domains` refuses what isn't a domain (`https://…`), `worker_timeout_seconds` what isn't above 0, and a name in `disabled_tools` or `enabled_tools` that no tool has is logged with the closest one.
- Notebooks the agent writes say which kernel and language they use, so Jupyter doesn't ask.
- The example scripts and notebooks run on a clean install.
- Changing settings in `/config` started a new conversation while the old one stayed on screen; the agent now carries it on.
- After a change in `/config`, a background task that finished while the agent was idle no longer started a turn; it does again, after `/resume` too.
- Sandboxed commands could not reach GitHub, despite its hosts being allowed, and git failed outright; commands no longer wait on the TUI's input.
- Commands the agent runs (`python3 train.py`) get the GPU too; only the host's own Python code did.
- `create_desktop_agent()` honours the code execution timeout, and `deep_learning: false` saved by the TUI is read back correctly.
- The agent sees an MCP server's tool schemas as published: nested objects, enums and array item types are no longer dropped, and arguments are sent under their own names.
- An MCP server entry with an invalid `type`, `available_to` or `modes` is left out with a warning, and kept in `mcp.json`, instead of being used with defaults. These warnings go to the log, not to stderr, and `streamable-http` is accepted as `http`.
- Workers get the file tools, and tool sets without a skill store keep the built-in skills.
- Several TUIs in one workspace no longer lose each other's sessions.
- The credentials file `~/.opendatasci/secrets/api.yaml` is now owner-only (0600).
- `model` / `secondary_model` default to their own provider's model.
- The Bedrock secondary model streams and handles prompt-caching usage.
- In `/config`, switching provider and entering its API key in one apply now works.
- In the TUI, Enter sends a message that ends with a fully typed `@file`, and a queued message with an attached file no longer shows formatting codes.

### Removed

- The built-in `data-science-education` skill.
- **BREAKING:** `MessageEvent`, which `Agent` never sent.
- `BaseSandbox.reset()`, `get_history()`, `reset_session()`, `create_worker_agent_tools()` and the `persist` flag of `ProfileDatasetTool`.
- **BREAKING:** `ToolName` enum (use each tool's `TOOL_NAME`), and `SKILL_LABELS`.
- **BREAKING:** `primary_temperature`, `azure_api_version`, and the skill domain settings (`skill_domains_directory`, `builtin_skill_domains_directory`); skill domains are now ordinary skills.
- Support for pre-5.5 Claude models.
- **BREAKING:** `BaseSessionManager` and its implementations: the conversation lives in the checkpointer only, keyed by `tenant_id` and `session_id`.
- **BREAKING:** plans are no longer stored by the context store (`save_plan()`, `get_current_plan()` and `clear_plans()` are gone): the plan is kept in the conversation's state until `/clear`, and `Plan` moved to `opendatasci.memory.plans`.
- **BREAKING:** the `render_image` tool and the `enable_image_rendering` setting, with the TUI's inline images and `ImageRenderEvent`; the agent shows figures in notebooks instead.

## [0.3.0] - 2026-09-08

### Added

- `render_image` tool shows a static image inline in the chat, or as a link to an HTML preview when the terminal can't display images.
- Live in-TUI configuration: `/theme`, `/model`, `/provider` and the secondary variants, with tab-completion.
- First-run onboarding wizard (system dependencies check, theme, provider, model and API key), with values saved to `~/.opendatasci/config.yaml`. **BREAKING:** `--provider` and `--model` flags removed; use `--config` or the wizard.
- `/config` (alias `/settings`) opens a configuration panel with an MCP servers editor.
- MCP client rewritten on the official `mcp` SDK, adding SSE transport and custom headers. **BREAKING:** `load_mcp_servers` and `create_mcp_tools(server_urls)` replaced by `MCPServerSpec` and `discover_mcp_tools(servers)`.
- Six built-in skill domains for kaggle.com, arxiv.org, huggingface.co, github.com, paperswithcode.com and finance.yahoo.com, with a new `[finance]` extra.
- `gh` (GitHub CLI) can run through `execute_cli_command`, with network limited to GitHub hosts and no access to host credentials.
- Background workers: `task` gains `run_mode`, with new `check_task`, `list_tasks`, `stop_task` and `monitor_task` tools, and results are saved to `.opendatasci/workers/outputs/`.
- Background task results reach the agent mid-turn, and the TUI starts a turn when a task finishes.
- `execute_python_code` can run in the background with live output. **BREAKING:** the foreground-only class is now `ExecutePythonCodeForegroundOnlyTool`.
- **BREAKING:** `Agent.resume_with_input()` and `resume_with_approval()` replace resuming through `astream()`, and `astream()` no longer drains finished tasks on its own.
- Turn summaries gain a `key_observations` field. **BREAKING:** supply it when building `TurnStepBatchSummary`.

### Changed

- Sandboxed code can use the host GPU or NPU when deep-learning packages are installed, with a one-time warning.
- The sandbox denies read access to all top-level dotfiles under `$HOME` and to macOS keychains and cookies.
- `fetch_url` can fetch any http(s) URL, and the `extra_web_domains` and `override_web_domains` settings are gone.
- Simpler TUI: shorter header (without the model and the number of files), no decorative emoji, a single braille spinner, and a more compact approval prompt.
- **BREAKING:** `[jax]` extra renamed to `[deep-learning]`, which now also installs PyTorch and Transformers.
- **BREAKING:** `enter_plan_mode` and `enter_self_review_mode` merged into `switch_agentic_mode`.
- **BREAKING:** `spawn_workers` is now `task`, with `WorkerTask` → `TaskTool.TaskDetails`, `BaseTaskManager` → `BaseBackgroundTaskManager`, and renamed factory functions and store keyword arguments (`context_store`, `skill_store`).
- **BREAKING:** `OpenDataSciSyncTool` removed; all tools extend `OpenDataSciBaseTool`.
- **BREAKING:** `report_progress` and its progress classes removed in favour of `monitor_task`.
- `list_tasks` returns JSON instead of a markdown table.

### Removed

- The `--list-providers` flag and unused TUI theme keys.

## [0.2.1] - 2026-07-21

### Fixed

- Streamed usage totals no longer double-count cached tokens.
- The TestPyPI publish workflow works again.

### Added

- Component tests for the TUI, model factories and sandbox runner.

## [0.2.0] - 2026-07-18

### Added

- Human-in-the-loop command approval for `execute_cli_command`, with a plain-language impact assessment and an interactive TUI prompt.
- Typed chat messages with provenance, and chat history compaction.
- Session plans that survive compaction.
- TUI message queue, with `/cancel-message` and `/cancel-all-messages`.
- Skill domains and a `list_skills` tool, with built-in domains for competitive data science, data science, education, deep learning, machine learning and quantitative analysis.
- `opendatasci.session` package for tracking a session's conversation threads.

### Changed

- Default models refreshed across all providers.
- Adaptive thinking for Claude 4.6+ models.
- Tools rewritten as classes, with no change in behavior.
- Only the current turn is kept as raw messages; older turns are summarized.
- Every TUI theme, including the color-blind-safe one, restyles the whole app.
- Ctrl+C and Esc stop a running turn instead of quitting; the message pane auto-scrolls with a releasable anchor.
- Sandbox command timeout raised from 30 minutes to 12 hours.
- Low-signal tools no longer clutter the TUI transcript.
- `connectorx` replaced by `duckdb`.
- `/compact` only confirms completion, and `/clear` starts a fresh thread and drops all conversation state.
- `OpenDataSciConfig.from_yaml` ignores unknown keys.

### Fixed

- camelCase tool-call arguments are no longer dropped.
- Command approval uses the secondary model, and fails closed if the assessment fails.
- A tool that raises no longer leaves a spinner running in the TUI.
- Smaller fixes to compaction, agent graph errors, message roles and timestamps.

### Removed

- `thinking_budget` config field (old config files still load).

## [0.1.0] - 2026-06-21

Initial public release.

### Added

- Autonomous agent that plans, writes Python, runs it in an OS-level sandbox, and iterates.
- Support for Anthropic, OpenAI, Gemini (AI Studio and Vertex AI), Bedrock, Azure OpenAI, Ollama and OpenAI-compatible servers.
- Skills for data science, machine learning, deep learning, quantitative analysis and competitive data science, plus custom skills in `.opendatasci/skills/`.
- Plan mode, self-review mode and code verification by a secondary model.
- Up to 3 concurrent worker agents.
- Web search, URL fetching, dataset profiling and interactive multiple-choice questions.
- Streaming terminal UI (`opendatasci`), Python SDK, and MCP server integration.
- Session memory with automatic compaction of long conversations.

[Unreleased]: https://github.com/f4roukb/open-data-sci/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/f4roukb/open-data-sci/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/f4roukb/open-data-sci/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/f4roukb/open-data-sci/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/f4roukb/open-data-sci/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/f4roukb/open-data-sci/releases/tag/v0.1.0
