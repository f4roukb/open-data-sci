# OpenDataSci

[![PyPI version](https://img.shields.io/pypi/v/open-data-sci.svg)](https://pypi.org/project/open-data-sci/)
[![Python versions](https://img.shields.io/pypi/pyversions/open-data-sci.svg)](https://pypi.org/project/open-data-sci/)
[![License](https://img.shields.io/pypi/l/open-data-sci.svg)](https://pypi.org/project/open-data-sci/)

**The open-source data scientist you run on your own infrastructure, with the model you choose.**

Give it your data and a goal: it explores, trains and evaluates models, and hands you notebooks, charts and files you can open and check. Use it as a terminal app, embed it as an async Python SDK, or deploy it as a multi-tenant service on AWS.

- **Your choice of model** — Anthropic, OpenAI, AWS Bedrock, Google Gemini/Vertex AI, Azure OpenAI, Ollama, or any OpenAI-compatible server ([details](#models))
- **Live notebooks** — on the desktop, the agent runs cells one by one and saves a standard `.ipynb`; your own edits are kept ([details](#notebooks))
- **Knowledge of your data** — a profile and notes for each dataset, saved as Markdown in your workspace and read in later sessions
- **Databases without shared passwords** — on the desktop, the agent queries your connections by name and never sees their credentials ([details](#databases))
- **Sandboxed code execution** — the agent's commands and notebook cells run in a sandbox that limits the files and sites they reach; they can still change or delete files in your workspace ([limits](https://opendatasci.readthedocs.io/en/stable/guides/sandbox-limits/#what-the-sandbox-does-not-protect))
- **Guided first run** — point it at a file or directory and a setup wizard handles the rest; every setting is also scriptable through YAML, environment variables, or the Python SDK
- **Parallel workers** — independent subtasks are split between up to 3 workers at a time, in the background if they take long
- **Extensible** — connect [MCP servers](#mcp-servers), remote or local, for extra tools, or add [custom skills](#custom-skills) to the built-in ones to specialise the agent for a domain
- **Serve it to other agents** — expose an agent over the [A2A protocol](#serving-over-a2a) from your own web app
- **Desktop and AWS cloud** — every stateful dependency (workspace, sandbox, memory, sessions, background tasks) sits behind an abstract interface with desktop and AWS implementations, and other cloud providers and stacks can be added the same way, so a multi-tenant deployment is a matter of swapping implementations rather than rewriting the agent ([details](#desktop-and-aws-cloud))

Full documentation, with guides to the whole Python SDK: https://opendatasci.readthedocs.io/en/stable/

## Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [First Launch: The Setup Wizard](#first-launch-the-setup-wizard)
- [TUI Reference](#tui-reference)
- [Slash Commands](#slash-commands)
- [The `/config` Panel](#the-config-panel)
- [File Attachments](#file-attachments)
- [Notebooks](#notebooks)
- [Computer use](#computer-use)
- [Python SDK](#python-sdk)
- [Desktop and AWS Cloud](#desktop-and-aws-cloud)
- [Serving over A2A](#serving-over-a2a)
- [Models](#models)
- [MCP Servers](#mcp-servers)
- [Databases](#databases)
- [Custom Skills](#custom-skills)
- [Environment Variables](#environment-variables)

---

## Installation

```bash
pip install "open-data-sci[anthropic]"
```

This installs the terminal app and the Python SDK, with Claude as the model. For another LLM provider, see [Extras](#extras).

**Requirements:**
- Python: 3.12
- Platform: macOS, Linux or Windows

> **On Windows, the agent's code is not sandboxed.** It runs as you, so it can read, change and delete anything your account can, and reach any site. To run it in a sandbox, use OpenDataSci in WSL2, which we recommend ([how](https://opendatasci.readthedocs.io/en/stable/get-started/installation/#windows)).

**You don't need to configure anything before running the TUI.** `opendatasci` alone launches an interactive setup wizard the first time it runs — see [First Launch](#first-launch-the-setup-wizard). The steps below matter if you want everything ready ahead of time (scripted installs, containers, CI), or if you're embedding OpenDataSci as a library rather than running the TUI.

### System dependencies

The sandbox that runs model-generated code shells out to native binaries that `pip` cannot install: `ripgrep` everywhere, plus `bubblewrap` and `socat` on Linux. Windows has no sandbox and needs only [Git for Windows](https://git-scm.com/downloads/win), whose Git Bash runs the commands. **The TUI detects a missing dependency on first launch and offers to install it for you** — you only need to install them by hand if you're setting things up ahead of time (scripted installs, containers, CI). The exact command for each platform is in [Installation](https://opendatasci.readthedocs.io/en/stable/get-started/installation/#system-packages).

### Extras

The package includes the terminal app (`opendatasci`), the desktop agent (`create_desktop_agent`), and support for OpenAI and OpenAI-compatible servers (e.g. vLLM). Every other LLM provider is an extra, as are the AWS and Google Cloud clients and serving over A2A. Combine them freely:

```bash
pip install "open-data-sci[anthropic]"  # with Claude
pip install open-data-sci               # with OpenAI or an OpenAI-compatible server
pip install "open-data-sci[aws]"        # with AWS Bedrock
pip install "open-data-sci[aws,a2a]"    # a service on AWS
```

| Extra | What it adds |
|-------|--------------|
| `anthropic`, `gemini`, `azure`, `ollama` | The LLM provider of that name |
| `aws` | AWS Bedrock, and the AWS backends (S3, DynamoDB, AgentCore) |
| `gcp` | Google Vertex AI |
| `a2a` | [Serving over A2A](#serving-over-a2a) |

Without the extra it needs, an LLM provider stops with the command that installs it. Libraries the agent's code needs (e.g. `yfinance` for the **`finance-yahoo-com`** skill) are not extras: the agent installs them into its own [Python environment](#python-environment) when needed.

### Python environment

On your own machine, the agent's code runs in a Python environment of its own, created once at `~/.opendatasci/pyenvs/default` with the core data science libraries (pandas, polars, DuckDB, scikit-learn, statsmodels, matplotlib, ...). The first launch sets it up behind a progress bar, so nothing needs installing by hand. The environment lives outside your workspace, so executed code can use it but not alter it. The agent runs it as `python3` in its shell commands, which reach only the domains you allow — GitHub, Hugging Face, arXiv and Yahoo Finance by default; the agent asks you before reaching any other, and you can allow more for good with `sandbox_allowed_domains`. Caches (downloaded models included) are kept in `~/.opendatasci/cache` between sessions, git commits as you, and a server the agent starts for you (Streamlit, Dash, ...) opens at `http://127.0.0.1:<port>`. The credentials you configure aren't passed to the sandbox: tools outside it use them for the agent (`query_database`, and `fetch_url` with `fetch_url_credentials`). Sandboxed code can read files in your workspace, though, including a `.env` you keep there.

The agent can add more with its `install_from_pypi` tool. A short list of trusted, everyday packages (MLflow, LightGBM, spaCy, GeoPandas, Streamlit, ...) install when it needs them; for any other, it asks you first, with the exact version and how many critical and high vulnerabilities are known in it. Only plain PyPI requirements are accepted, as prebuilt wheels, with your API keys withheld from the installer, and the preinstalled libraries keep their versions. The **`python-environment`** skill documents the environment and the installable libraries, including MLflow experiment tracking.

**Deep learning** (PyTorch, JAX, Flax, Transformers, Sentence-Transformers) is off by default because it adds several gigabytes. The first launch asks whether to include it, or set `OPENDATASCI_DEEP_LEARNING=true` (or `deep_learning: true` under `desktop:` in a config file) before launching. It is required for the **`deep-learning`** skill.

> **Sandboxed code can use your GPU, which exposes the host kernel's GPU driver to it.** This covers NVIDIA on Linux and WSL2, Apple Silicon on macOS, and NPUs (Intel's on Linux, Apple's Neural Engine). It is a different risk than the sandbox's filesystem and network limits, and nothing caps how much of the GPU code uses. Turn it off with `/config` → Sandbox → GPU access, `OPENDATASCI_GPU_ACCESS=false`, or `gpu_access: false` under `desktop:` in a config file. See the documentation for the full breakdown (what is exposed, which frameworks use the GPU on each platform, and the underlying risk).

---

## Quick Start

Point OpenDataSci at your data — nothing else required:

```bash
opendatasci data.csv
```

On a first run, a wizard walks you through picking a provider/model and entering whatever secret it needs (e.g. an API key) — see [First Launch](#first-launch-the-setup-wizard). Everything you enter is remembered for next time, so this only happens once per machine, not once per project.

If you already have an API key set (as an environment variable or in a `.env` file in the working directory), the wizard skips straight past that field:

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
```

```bash
opendatasci data.csv
```

Everything — provider, model, secondary model, theme — can also be changed after launch without restarting, from the `/config` panel (alias `/settings`; see [Slash Commands](#slash-commands)).

### Setup with a config file

For a reusable configuration across projects, create a YAML file and pass it with `--config`. Whatever the file sets is used as-is; anything it leaves out (including provider/model selection, which then falls back to the wizard) is still picked up interactively.

```yaml
# datasci.yaml
provider: anthropic
model: claude-opus-5-6
secondary_provider: openai
secondary_model: gpt-6-luna
```

```bash
opendatasci data.csv --config datasci.yaml
```

An annotated config file ships for every supported provider.

### Quick start with the Python SDK

```python
from opendatasci import create_desktop_agent, Invocation

async with create_desktop_agent("data.csv") as agent:
    invocation = Invocation.from_text(
        "Summarise this dataset and train a model on the target column."
    )
    async for event in agent.astream(invocation):
        print(event)
```

There's no wizard here — the SDK is not the TUI, so provide `config=OpenDataSciConfig(...)` (or set env vars) up front, and [build the agent's Python environment](https://opendatasci.readthedocs.io/en/stable/get-started/installation/#set-up-the-agents-python-environment) once per machine (launching the TUI once does it too). See [Python SDK](#python-sdk) below for more, including custom providers.

---

## First Launch: The Setup Wizard

The first time you run `opendatasci`, a wizard welcomes you, then asks for whatever isn't set yet, one step per screen:

- **Theme**, then whichever of the primary and secondary provider and model aren't already set. Set any of these ahead of time with `--config` (see [Setup with a config file](#setup-with-a-config-file)), and the wizard only asks about what the file leaves out.
- **Credentials** the chosen providers still need: an API key, an Azure endpoint, a GCP project ID. A value already in your environment or `.env` is not asked for.
- **Deep learning**, when the agent's Python environment still has to be built (see [Python environment](#python-environment)).

Its last page says briefly what happens next. Nothing is installed or saved until you pick **Begin setup**. Setup then installs any missing sandbox packages (`ripgrep`, and on Linux `bubblewrap` and `socat`; `sudo` asks for your password), builds the Python environment, saves your choices (credentials to `~/.opendatasci/secrets/api.yaml`) and starts the chat. If your system's package manager is busy, for example with automatic updates, setup says so and lets you wait for it, go back, or quit and set up later.

The packages and the environment are required, so there is no skipping them: if a step fails, try again, go back, or quit. **Shift+Tab** or **Escape** goes back a step at any point, and **Ctrl+D** quits without changing anything. Once everything is set up, later launches go straight to the chat. Environment variables and `.env` always take precedence over saved credentials.

Installing the [system dependencies](#system-dependencies) ahead of time, for scripted installs, Docker images or CI, takes that part out of the wizard.

Everything the wizard sets can be changed afterwards, live, from the `/config` panel — see [The `/config` panel](#the-config-panel).

---

## TUI Reference

```
opendatasci PATH [OPTIONS]
```

### Arguments

| Argument | Description |
|----------|-------------|
| `PATH` | Data file or directory to load into the workspace. Defaults to the current directory when omitted |

### Options

| Flag | Description |
|------|-------------|
| `--config FILE` | Path to a YAML file containing `OpenDataSciConfig` fields. Fields it sets are used as-is; anything it doesn't set (including theme, which it never sets) is picked interactively on startup |
| `--version` | Print the installed version, then exit |

Provider, model, secondary provider/model, theme, and API keys are set through `--config`, environment variables/`.env`, or the interactive wizard/`/config` panel. If you're scripting a launch and want it to never prompt, use `--config` (and make sure any secrets it needs are in the environment).

### Examples

```bash
# Minimal — analyse a single file, wizard fills in whatever's missing
opendatasci data.xlsx

# Fully non-interactive, everything resolved from the file + env
opendatasci data.csv --config datasci.yaml

# Bedrock, credentials from the environment, model/provider from the file
OPENDATASCI_AWS_REGION=us-west-2 opendatasci ./project/ --config examples/configs/config_bedrock.yaml
```

---

## Slash Commands

Type `/` in the input box to trigger autocomplete. All commands are available at any time.

| Command | Description |
|---------|-------------|
| `/cancel-all-messages` | Cancel all messages queued while the agent was busy |
| `/cancel-message` | Cancel the most recently queued message |
| `/clear` | Clear conversation context (workspace files are untouched) |
| `/compact` | Summarise and compress conversation history to free up context; text after it says what to remember (`/compact keep the model scores`) |
| `/config` (alias `/settings`) | Open the [configuration panel](#the-config-panel) — theme, models, providers, MCP servers, and more |
| `/help` | Show all available commands |
| `/ls-workspace` | List all files currently in the workspace |
| `/models` | Jump straight into `/config`'s Models section (primary/secondary provider and model) |
| `/resume` | List the earlier conversations in this workspace; `/resume 2` carries on the second one |
| `/when-done` | Send the text after it only once the agent has given its final answer (`/when-done now write the report`) |
| `/exit` | Quit OpenDataSci |

Switching provider or model from `/config` rebuilds the agent in the background, and the conversation carries on; if the new provider/model fails to start (e.g. a missing API key), the error is reported and your current session keeps running untouched.

Each conversation is saved in the session's temporary folder whenever the agent answers or asks you something, so `/resume` can pick it up after you quit, even if the agent was waiting on your answer. The list covers the workspace's conversations since the machine last restarted; resuming one copies it, and the original stays as it was.

Sending a message while the agent is starting, working or waiting for your approval doesn't reject it — it's pinned above the input box, in grey, and reaches the agent at its next step, so you can correct it as it works (while it asks you a question, what you type is the answer, except a message you had already started). Use `/cancel-message` or `/cancel-all-messages` to discard queued messages instead of waiting for them to run.

Stopping the agent (`Escape`) keeps what it was asked and what it did so far, so you can carry on from there; messages you had queued are then sent at once.

The model decides which commands to ask you about, so a command that changes or deletes files in your workspace can run without a prompt, and workers never ask. **Keep a copy of data you can't afford to lose** ([details](https://opendatasci.readthedocs.io/en/stable/guides/sandbox-limits/#what-the-sandbox-does-not-protect)).

When the agent asks for approval, it shows the command. **No** is preselected; press `↑` then `Enter` to approve. If you're in the middle of typing, the keyboard stays with your message until you press `Tab` or send it.

To say what the agent should do *after* it has finished, use `/when-done`: the message waits until the agent has given its final answer, after anything else queued and any background-task updates, even if the agent asks you something first. Several `/when-done` messages run one after the other, each once the agent has answered the previous one. If a turn ends in an error or you stop it, they wait for the next answer.

When the agent schedules work in the background (e.g. concurrent worker agents running an ensemble sweep), a **Background** line in the header shows which tasks are still running. You don't need to check back manually — as soon as a background task finishes, the agent picks it up and continues on its own.

File and folder paths in the agent's messages are links: clicking one shows it in your file manager, with the file selected.

---

## The `/config` Panel

Run `/config` (or `/settings` — same command, either name works) to open a navigable menu covering every setting the agent needs, organised into sections:

| Section | What's in it |
|---------|--------------|
| **Context** | Autocompaction threshold (tokens after which the context is compacted mid-turn) |
| **Display** | Theme; Tips (toggle the rotating footer hints); Tool calls (show each tool the agent runs — off by default, so only the agent's running commentary on what it is doing is shown) |
| **Integrations** | **MCP Servers** — add, verify, or remove [MCP servers](#mcp-servers) the agent can call, either by loading candidates from an `mcp.json` file or entering one manually (name, URL, transport, headers), and pick the agentic modes each server is enabled in; **Custom skills** — point at a folder of [custom skills](#custom-skills) (applies to the current session only) |
| **Models** | Grouped under **Primary Model** (provider, model) and **Secondary Model** (provider, model) — picking a new provider resets its paired model to that provider's default, and the model choices offered depend on whichever provider is currently selected |
| **Personalization** | Agent display name |
| **Providers** | Credentials and endpoints per provider: Anthropic / OpenAI / Google API keys, Azure OpenAI API key and endpoint, Bedrock region, Vertex AI project and location, and the server URL for Ollama / OpenAI-compatible servers. API keys are masked, and credentials are saved to `~/.opendatasci/secrets/api.yaml` (owner-only) |
| **Sandbox** | Code execution timeout (max seconds for one command in the desktop sandbox); Notebook cell timeout (max seconds a notebook cell runs before it is interrupted); GPU access (whether sandboxed code can use the machine's GPU or NPU, on Linux and macOS) |
| **Subagents** | Worker timeout (max seconds a spawned worker may run; empty for no limit) |
| **Tools** | Turn each built-in tool of the running agent on or off |

Navigate with arrow keys and Enter, back out a level with Escape. Nothing is applied until you leave the panel and pick **Save changes** (or **Discard changes**, or **Keep editing**). A model or provider change then applies in the background — a failed switch (bad key, unreachable server) leaves your current session running untouched and reports the error instead.

### Key bindings

| Key | Action |
|-----|--------|
| `Ctrl+C` | Stop the running agent turn; press twice while idle to quit |
| `Ctrl+L` | Clear conversation |
| `Escape` | Stop the running agent turn (an open completion popup or pending paste is dismissed first); while idle, focus input box; step back a level in `/config` |
| `Tab` | Cycle `@file` and `/command` completions; go to a pending approval |
| `↑` / `↓` | Navigate input history or completion suggestions |

### Themes

Pick a theme in the setup wizard, or switch live any time from `/config` → Display → Theme — no restart required.

| Name | Description |
|------|-------------|
| `dark (colorblind)` | Dark background, colorblind-friendly (built-in default) |
| `dark` | Dark background with muted blue accents |
| `light` | Light background with dark text |
| `light (colorblind)` | Light background, colorblind-friendly |

---

## File Attachments

Attach files or code snippets to any message using the `@` prefix:

```
@path/to/file.py                      # attach an entire file
@"path/to/my file.csv"                # quote a name with spaces (Tab does it for you)
```

While typing, matching files are discovered relative to your current working directory. The message sent to the agent carries a reference to the resolved absolute path rather than the file's content — the agent reads the file itself using its own file-reading tool.

---

## Notebooks

Ask the agent to work in a notebook ("explore this dataset in a notebook") and it switches to notebook mode: it writes cells and runs them one by one in a kernel that keeps its variables, like Jupyter, instead of running commands. Notebooks are saved as `.ipynb` files in `opendatasci/notebooks/` in the workspace, with their outputs and figures, so you can open them in Jupyter or VS Code. Each notebook has its own kernel, which runs in the same sandbox as the agent's commands, reaching the same allowed domains. The agent is told to ask for your approval before running a cell that could disrupt your machine, as for commands, and before deleting a cell you didn't ask it to delete, but the model makes that call: nothing enforces it, and a cell can change or delete files in your workspace without a prompt. If you edit a notebook while the agent works on it, your changes are kept: the agent changes or runs a cell only as it last read it. Notebook mode is desktop-only.

---

## Computer use

Ask the agent to show you its work in an app ("open the notebook in VS Code") or to look at your screen, and it switches to computer-use mode. It opens a workspace file or folder in its default app, or in the app you name. When there is no default, it gets the apps on your computer that can open the file and picks the one you asked for, or asks you. It can take screenshots of your screen, which it then sees. Both ask for your approval unless the model judges that you asked for them, and the screenshot request says what the agent wants to see. It works on macOS and on Linux desktops (Wayland and X11). On Linux, screenshots capture the whole screen, and GNOME asks for permission the first time. On macOS, give your terminal the Screen Recording permission.

---

## Python SDK

The async-first Python API gives full programmatic control over the agent, independent of the TUI — this is what you reach for to embed OpenDataSci in a script, a service, a desktop app, or a notebook.

### Basic usage

```python
from opendatasci import Invocation, create_desktop_agent

async with create_desktop_agent("sales.xlsx") as agent:
    async for event in agent.astream(
        Invocation.from_text("What is the average revenue by region?")
    ):
        print(event)
```

### Custom provider and model

```python
from opendatasci import Invocation, OpenDataSciConfig, create_desktop_agent

config = OpenDataSciConfig(
    provider="openai",
    model="gpt-6.2-sol",
    openai_api_key="sk-...",
)

async with create_desktop_agent("data.parquet", config=config) as agent:
    async for event in agent.astream(
        Invocation.from_text("Train a gradient boosting model on the target column.")
    ):
        print(event)
```

There's no wizard here — `OpenDataSciConfig` is a plain `pydantic-settings` model that never prompts for anything, so code built on the SDK directly is responsible for supplying whatever the chosen provider needs, same as any other library. [Settings](https://opendatasci.readthedocs.io/en/stable/guides/settings/) lists every field with its environment variable and default, and [Create an agent](https://opendatasci.readthedocs.io/en/stable/guides/create-an-agent/) covers batch processing and long-lived sessions.

---

## Desktop and AWS Cloud

OpenDataSci runs both on the desktop and in the AWS cloud. Every stateful dependency it relies on — where it stores data, where it runs code, where it keeps memory — sits behind an abstract interface (workspace, sandbox, Python environment, notebooks, project memory, conversation checkpoints, background tasks, skill registry, MCP servers, computer use, agent messaging). The desktop implementations are the defaults; the AWS ones (S3 for the workspace, skills and MCP servers, DynamoDB for project memory and background tasks, Bedrock AgentCore for code execution) make a stateless, multi-tenant service — see [Deploy on AWS](https://opendatasci.readthedocs.io/en/stable/deploy/aws/). Support for other cloud providers, technologies and stacks can be added by implementing the same interfaces, and the agent keeps working unchanged.

---

## Serving over A2A

`create_a2a_routes` serves an agent to other agents over the [A2A protocol](https://a2a-protocol.org). It returns plain Starlette routes, so they mount into a web app you own, next to your own routes and middleware:

```python
from fastapi import FastAPI
from opendatasci import Agent
from opendatasci.api.a2a import agent_card, create_a2a_routes


def build_agent(
    tenant: str, context_id: str
) -> Agent: ...  # an Agent for this tenant's data and this conversation


app = FastAPI()
card = agent_card(url="https://agents.example.com/a2a")
app.router.routes.extend(create_a2a_routes(build_agent, card, rpc_url="/a2a"))
```

The agent is built per request, so the service holds no state of its own: the A2A `tenant` picks the data, `contextId` the session, and a question or an approval request pauses the task as `input-required` until the client answers. Runnable examples serve it locally or statelessly on AWS.

---

## Models

OpenDataSci supports every major LLM provider. Pass `provider`/`model` in your `--config` YAML or `OpenDataSciConfig`, or pick them from the setup wizard / `/config` → Models.

| Provider | Value | [Extra](#extras) | Default model |
|----------|-------|------------------|---------------|
| Anthropic *(default)* | `anthropic` | `anthropic` | `claude-opus-5-6` |
| OpenAI | `openai` | none | `gpt-6.2-sol` |
| OpenAI-compatible server (e.g. vLLM) | `openai_compatible_server` | none | `Qwen/Qwen3.5-4B` |
| AWS Bedrock | `bedrock` | `aws` | `us.anthropic.claude-opus-5-6` |
| Google Gemini | `gemini` | `gemini` | `gemini-4-hydrogen` |
| Google Vertex AI | `vertexai` | `gcp` | `gemini-4-hydrogen` |
| Azure OpenAI | `azure` | `azure` | `gpt-6.2-sol` |
| Ollama | `ollama` | `ollama` | `qwen3.5:9b` |

Claude Opus 5.6 requires 30-day data retention, which on Bedrock you may have to turn on for your AWS account. Under zero data retention, set `model` to Claude Opus 5.5 instead (`claude-opus-5-5`, `us.anthropic.claude-opus-5-5`).

Bedrock requires an AWS region (`aws_region`, `OPENDATASCI_AWS_REGION`), which decides where your data is processed. In an EU region (`eu-*`) the defaults are `eu.anthropic.claude-opus-5-5` and `eu.anthropic.claude-haiku-5-5`, as Bedrock has no EU profile for Opus 5.6.

Local providers (`ollama`, `openai_compatible_server`) support **Qwen 3.5 up to Qwen 4** (e.g. `qwen3.5:9b`, `qwen3.5:27b`, `qwen3.8:27b` on Ollama; `Qwen/Qwen3.5-4B` on vLLM). Serve them with tool calling enabled.

---

## MCP Servers

Connect the agent to external [Model Context Protocol](https://modelcontextprotocol.io) servers to give it additional tools. A server is either remote, at a `url` over `http` (Streamable HTTP, the default) or `sse` (Server-Sent Events), or local, run by a `command` such as `npx` or `uvx`.

### From the TUI

The easiest path: `/config` → Integrations → MCP Servers. Load candidate servers from an existing `mcp.json` file (pick which to add — these are added as-is, with no connectivity check), or add one manually (name, transport, and URL and headers, or command and environment variables) — a manually-added server is tested and must connect successfully before it's kept. Select a server to choose who gets its tools (the agent, its workers, or both) and the agentic modes it is enabled in (execution, plan, self-review, notebook, computer use; all by default), or to remove it.

Tools are (re)discovered from every configured server at the start of each turn, not just once at startup, so enabling/disabling tools on the server side takes effect without restarting OpenDataSci.

### Local servers

A server with a `command` is started with the agent and kept running until you quit:

```json
{
  "mcpServers": {
    "files": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/home/me/reports"],
      "env": {"SOME_API_KEY": "..."}
    }
  }
}
```

**It runs as you, outside the sandbox, so only add servers you trust.** It gets the variables in `env` and a few such as `PATH` and `HOME`, not your API keys. It runs in your home folder, so give full paths. If it takes long to start the first time, while `npx` downloads it, its tools join at a later message.

Local servers come from `/config`, `~/.opendatasci/integrations/mcp.json`, a `--config` file or the SDK. Environment variables and `.env` can't add one, nor can a tenant's `mcp.json` in the cloud: a `.env` in your workspace could have come with a project you downloaded, or been written by the agent. For the same reason, keep a `--config` file that has one outside the workspace.

### When a server is down

Its tools are missing until it is back. The terminal app shows a short notification when a server becomes unavailable and when it is available again, and the agent knows, so it can say so. With the SDK, `agent.unreachable_mcp_servers` has the names and the reasons.

### For the agent, its workers, or both

A server's tools go to the main agent only, unless you set `available_to`: `agent` (the default), `workers` (only the workers the agent starts for subtasks) or `all` (both). In the TUI, select the server and press Enter on **Available to**.

```json
{
  "mcpServers": {
    "company-docs": {
      "url": "http://localhost:8080/mcp",
      "available_to": "all"
    }
  }
}
```

### Per agentic mode

These settings are for the main agent: workers have no modes. A server's tools are offered in every agentic mode unless its `modes` setting lists the ones to offer them in, among `execution`, `plan`, `self_review`, `notebook` and `computer_use`. For example, a server for driving desktop apps can be kept to computer use mode:

```json
{
  "mcpServers": {
    "desktop-apps": {
      "url": "http://localhost:8080/mcp",
      "modes": ["computer_use"]
    }
  }
}
```

An entry with an invalid setting is left out, with a warning in the log.

A `--config` file's `desktop: mcp_servers:` are used as well; a server in both, by URL or command, is taken from `mcp.json`, which `/config` edits. There, and in the SDK, `type` and `transport` are the same setting.

### Via the SDK

```python
from opendatasci import OpenDataSciConfig, create_desktop_agent
from opendatasci.configs import DesktopConfig
from opendatasci.tools import MCPServerSpec, MCPTransport

server = MCPServerSpec(name="my-server", url="http://localhost:8080", transport=MCPTransport.HTTP)
config = OpenDataSciConfig(desktop=DesktopConfig(mcp_servers=[server]))

async with create_desktop_agent("data.csv", config=config) as agent:
    ...
```

---

## Databases

On the desktop, the agent can query your PostgreSQL and MySQL databases with its `query_database` tool. Give each connection a name and a URL, in `~/.opendatasci/secrets/api.yaml` (owner-only), under `desktop:` in a `--config` file, or the `OPENDATASCI_DATABASE_CONNECTIONS` environment variable (JSON):

```yaml
# ~/.opendatasci/secrets/api.yaml
database_connections:
  sales: postgresql://analyst:password@db.internal:5432/sales
  events: mysql://analyst:password@db.internal:3306/events
```

Sandboxed commands can't reach databases, so each query runs outside the sandbox, in the agent's Python environment with only that connection's URL, and its result is saved as a Parquet file in the workspace for the agent to analyse. The agent sees connection names, never URLs or passwords. It connects through DuckDB, which downloads its own signed extension for the database on first use. Percent-encode special characters in the password (`@` is `%40`). Other databases aren't supported: export their tables to the workspace.

Only a single reading query is accepted (`SELECT`, `WITH`, …): scripts, and statements such as `UPDATE` or `DROP`, are refused. The connection is read-only too, so the server refuses changes made by a function the query calls. Not every side effect counts as a change, so still **connect as a read-only user.** Database files (SQLite, DuckDB) don't need a connection: the agent queries them directly. If you give one anyway, the agent is told where the file is.

---

## Custom Skills

Skills use the open [Agent Skills](https://agentskills.io/specification) format, so skills written for other compatible agents plug in unchanged. OpenDataSci ships several built-in skills; you can add your own at the workspace level or point the agent at any directory you choose. Ask the agent to write a skill and it saves one to the workspace's `.opendatasci/skills/`, ready for this session and later ones.

### Workspace skills (recommended)

Place skill folders inside `.opendatasci/skills/` in your workspace directory — they are picked up automatically, no configuration needed:

```
<workspace>/
└── .opendatasci/
    └── skills/
        └── forecasting/
            ├── SKILL.md             # skill named "forecasting"
            └── references/
                └── seasonality.md   # detail the instructions point to
```

### File format

Each skill is a folder named after the skill, holding a `SKILL.md`: YAML frontmatter with a `name` (lowercase letters, digits and hyphens, matching the folder) and a `description` of what the skill does and when to use it, followed by the instructions. The agent sees every skill's description and loads the instructions when relevant; files the instructions point to (e.g. `references/seasonality.md`) are loaded on demand.

```markdown
---
name: forecasting
description: Time-series forecasting methodology. Use when predicting future values of a series.
---
# Forecasting

When forecasting, always... For seasonal data, load `references/seasonality.md`.
```

### Global skills directory

To share skills across workspaces, set `OPENDATASCI_SKILLS_DIRECTORY` in your environment or `.env` file — or point `/config` → Integrations → Custom skills at it live from inside the TUI:

```bash
OPENDATASCI_SKILLS_DIRECTORY=/home/user/my-skills
```

This directory is scanned *in addition to* the workspace `.opendatasci/skills/` directory and the built-in skills. When two sources define a skill with the same name, the later source wins (built-ins → workspace → `OPENDATASCI_SKILLS_DIRECTORY`).

You can also pass `skills_directory` directly when using the Python SDK:

```python
from opendatasci import OpenDataSciConfig, create_desktop_agent

config = OpenDataSciConfig(skills_directory="/home/user/my-skills")

async with create_desktop_agent("data.csv", config=config) as agent:
    ...
```

---

## Environment Variables

Each variable below is also settable as a field on `OpenDataSciConfig` directly in the Python SDK — use whichever fits your setup.

| Variable | Description |
|----------|-------------|
| `OPENDATASCI_MODE` | `desktop` (default), on your own machine, or `cloud`, for an agent served to others |
| `OPENDATASCI_PROVIDER` | LLM provider for the primary model (default: `anthropic`) |
| `OPENDATASCI_MODEL` | Primary model identifier (default: provider default) |
| `OPENDATASCI_SECONDARY_PROVIDER` | Provider for the secondary model (default: same as `OPENDATASCI_PROVIDER`) |
| `OPENDATASCI_SECONDARY_MODEL` | Secondary model for lightweight tasks (default: provider default) |
| `OPENDATASCI_NAME` | Agent display name, injected into all system prompts (default: `Sai`) |
| `ANTHROPIC_API_KEY` | API key for the Anthropic provider |
| `OPENAI_API_KEY` | API key for the OpenAI / OpenAI-compatible server provider |
| `GOOGLE_API_KEY` | API key for the Google Gemini provider |
| `AZURE_OPENAI_API_KEY` | API key for the Azure OpenAI provider. If unset, a service principal is used (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`) |
| `OPENDATASCI_AWS_REGION` | AWS region for Bedrock, which requires it. The default models follow it |
| `GOOGLE_CLOUD_PROJECT` | GCP project ID for Vertex AI |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI region / location |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource endpoint URL (requests use the v1 GA API, `{endpoint}/openai/v1/`) |
| `OPENDATASCI_LLM_SERVER_BASE_URL` | Custom API base URL — used by `ollama` and `openai_compatible_server` providers |
| `OPENDATASCI_LLM_SERVER_API_KEY` | API key for an `openai_compatible_server` started with one (e.g. vLLM's `--api-key`) |
| `OPENDATASCI_MCP_SERVERS` | MCP server definitions — see [MCP Servers](#mcp-servers) |
| `OPENDATASCI_DATABASE_CONNECTIONS` | Databases the agent may query, as JSON `{"name": "url"}` — see [Databases](#databases) |
| `OPENDATASCI_FETCH_URL_CREDENTIALS` | `Authorization` header `fetch_url` sends to each host, as JSON `{"api.github.com": "Bearer <token>"}` |
| `OPENDATASCI_DISABLED_TOOLS` | Built-in tools the agent is not given, as a JSON list of names (also `/config` > Tools) — see [Built-in tools](https://github.com/f4roukb/open-data-sci/blob/main/libs/open-data-sci/docs/guides/tools.md#built-in-tools) |
| `OPENDATASCI_ENABLED_TOOLS` | Built-in tools kept on even if a release ships them off, as a JSON list of names |
| `OPENDATASCI_SKILLS_DIRECTORY` | Path to a directory of user-defined skill folders |
| `OPENDATASCI_BUILTIN_SKILLS_DIRECTORY` | Path to the built-in skills directory (defaults to the bundled skills) |
| `OPENDATASCI_WORKER_TIMEOUT_SECONDS` | Max seconds each worker the agent waits for may run (default: `300`) |
| `OPENDATASCI_AUTOCOMPACTION_THRESHOLD` | Token count at which context is compacted mid-turn (default: `250000`), or earlier if it no longer fits the model |
| `OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT` | Max seconds for a single sandboxed command (default: `1800`) |
| `OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT` | Max seconds a notebook cell runs before it is interrupted (default: `1800`) |
| `OPENDATASCI_SANDBOX_ALLOWED_DOMAINS` | Domains sandboxed code may reach without asking, as a JSON list (default: GitHub, Hugging Face, arXiv, Yahoo Finance) |
| `OPENDATASCI_GPU_ACCESS` | Let sandboxed code use the machine's GPU or NPU, on Linux and macOS (default: `true`) |
| `OPENDATASCI_DEEP_LEARNING` | Include the deep-learning frameworks in the desktop Python environment (default: `false`) |

A `.env` file in the working directory is loaded automatically at startup. A `--config` YAML file's fields take precedence over environment variables and `.env`, which in turn take precedence over whatever the setup wizard has saved to `~/.opendatasci/settings/global.yaml` and `~/.opendatasci/secrets/api.yaml`.
