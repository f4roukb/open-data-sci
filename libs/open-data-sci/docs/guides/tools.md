# Tools and modes

The agent works through tools: it runs commands, reads files, searches the web, asks you questions. This page lists the built-in ones and how to choose among them. To give the agent tools from elsewhere, connect [MCP servers](mcp-servers.md).

## Turn tools off

Name the tools to take away:

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig(disabled_tools=["web_search", "fetch_url"])
```

The agent's workers lose them too.

`enabled_tools` is the opposite: it keeps a tool that a later version might turn off by default. It can't give the agent a tool whose requirement is missing.

To list the tools that can be turned off, for a settings screen for example, use `agent.builtin_tools`. It maps each name to a short description, whether the tool is on or off.

## Give access to a private API

`fetch_url` can send credentials to the hosts you choose, as the `Authorization` header:

```python
import os

from opendatasci import OpenDataSciConfig

token = os.environ["GITHUB_TOKEN"]
config = OpenDataSciConfig(
    fetch_url_credentials={"api.github.com": f"Bearer {token}"}
)
```

A host is a name, or `*.example.com` for its subdomains. The agent knows which hosts have credentials, but never sees them, and neither does the code it runs.

## Modes

The agent is in one mode at a time, which decides the tools it has. It switches by itself, with `switch_mode`, when the work calls for it:

| Mode | What it is for | What changes |
|---|---|---|
| `execution` | Doing the work. The default | |
| `plan` | Thinking a complex task through | No workers |
| `self_review` | Checking its own work | No workers |
| `notebook` | Working in [notebooks](notebooks.md) | Has the notebook tools. Runs code in cells, not commands, and has no workers |
| `computer_use` | Working with [apps on your screen](../api/computer_use.md) | Has the computer-use tools |

Desktop agents have the first four, and computer use on macOS, and on Linux with a desktop. An `Agent` you build yourself has notebook and computer-use modes if you give it their managers.

To keep the agent in execution mode, disable `switch_mode`.

## Built-in tools

"Desktop" means an agent whose workspace is on this machine.

### Code and files

| Tool | What it does | Available |
|---|---|---|
| `execute` | Runs a shell command in the sandbox, and waits for it or not | Always |
| `install_from_pypi` | Installs Python packages | With a managed [Python environment](python-environment.md) |
| `list_python_packages` | Lists the Python packages it can use | Without a managed Python environment, and for workers |
| `read_file`, `edit_file`, `write_file` | Read and change text files | Always |
| `grep`, `list_workspace_files` | Search and list files | Desktop |
| `view_image` | Looks at an image, such as a chart it made. Turn it off for a model that can't see images | Desktop |

### Data

| Tool | What it does | Available |
|---|---|---|
| `profile_dataset` | Computes a dataset's shape, types, missing values and distributions | Desktop |
| `read_dataset_info`, `update_dataset_info` | Keep notes on a dataset [from one conversation to the next](../api/memory.md) | Always |
| `query_database` | Runs a reading query on one of your [databases](databases.md) | Desktop, with `database_connections` |

### Web

| Tool | What it does | Available |
|---|---|---|
| `web_search` | Searches the web | Desktop |
| `fetch_url` | Downloads a page or a file | Desktop |

### Working with you

| Tool | What it does | Available |
|---|---|---|
| `ask_user_mcq` | [Asks you a question](questions-and-approvals.md), with choices | Always |
| `list_skills`, `load_skill` | Find and load [skills](../api/skills.md) | Always |
| `switch_mode` | Enters another [mode](#modes) | Always |
| `exit_plan_mode`, `exit_self_review_mode`, `exit_notebook_mode`, `exit_computer_use_mode` | Leave it. They go with `switch_mode` | In their mode |

### Workers and other agents

| Tool | What it does | Available |
|---|---|---|
| `task` | Gives subtasks to [workers](../api/tasks.md) | In execution and computer-use modes |
| `check_task`, `list_tasks`, `monitor_task`, `stop_task` | Follow and stop background work | Always |
| `list_agents`, `message_agent` | Find and write to the [other agents](../api/communication.md) in the workspace | With messaging, as on the desktop |

### Notebooks

In notebook mode:

| Tool | What it does |
|---|---|
| `list_notebooks`, `grep_notebook`, `read_notebook`, `read_notebook_cell` | Find and read notebooks |
| `edit_notebook_cell`, `modify_notebook_cell_type`, `move_notebook_cell`, `delete_notebook_cell`, `clear_notebook_outputs` | Change them |
| `execute_notebook_cell` | Runs a cell |
| `interrupt_notebook_kernel`, `restart_notebook_kernel` | Control the kernel |

### Computer use

In computer-use mode:

| Tool | What it does |
|---|---|
| `open_file_on_screen` | Opens a workspace file in one of your apps |
| `list_desktop_windows` | Lists the open windows |
| `take_screenshot` | Looks at your screen |

## Reference

::: opendatasci.tools.AgentMode
