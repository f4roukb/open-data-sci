# Built-in tools

The tools the agent is given, by name: the names `disabled_tools` and `enabled_tools` take ([Configuration](../api/config.md#tools)), and `agent.builtin_tools` lists, each with a short description. Some are given only when the agent has what they need.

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
| `list_skills`, `load_skill` | List the skills and load one, or a file bundled with it ([Skills](../api/skills.md)) | Always |
| `switch_mode` | Enters plan, self-review, notebook or computer-use mode; `exit_plan_mode`, `exit_self_review_mode`, `exit_notebook_mode` and `exit_computer_use_mode` leave them and go with it | Always (notebook mode with a notebook manager, computer-use mode with a computer-use manager) |
| `list_notebooks`, `grep_notebook`, `read_notebook`, `read_notebook_cell`, `edit_notebook_cell`, `modify_notebook_cell_type`, `delete_notebook_cell`, `move_notebook_cell`, `clear_notebook_outputs`, `execute_notebook_cell`, `restart_notebook_kernel`, `interrupt_notebook_kernel` | Work in notebooks ([Notebooks](../api/session.md#notebooks)) | In notebook mode, with a notebook manager |
| `open_file_on_screen`, `list_desktop_windows`, `take_screenshot` | Open workspace files in the user's apps and see their screen ([Computer Use](../api/computer_use.md)) | In computer-use mode, with a computer-use manager and a local workspace |
| `task` | Spawns workers for independent subtasks ([Background Tasks](../api/tasks.md)) | Always |
| `check_task`, `list_tasks`, `monitor_task`, `stop_task` | Follow and stop background tasks | Always |
| `list_agents`, `message_agent` | List and message the other agents in the workspace ([Agent Messaging](../api/communication.md)) | With a `cross_session_manager` |
| `web_search`, `fetch_url` | Search the web, and fetch a URL into a session temp file whose path it returns; `fetch_url` sends the configured `fetch_url_credentials` to matching hosts | Local workspaces |
| `ask_user_mcq` | Asks the user a multiple-choice question, pausing the turn | Always |

MCP servers' tools come on top of these, for the servers available to the agent and in the modes each is enabled in ([Configuration](../api/config.md#tools)).
