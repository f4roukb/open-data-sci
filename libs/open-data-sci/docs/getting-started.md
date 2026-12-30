# Getting Started

## Installation

```bash
pip install "open-data-sci[anthropic]"
```

This installs the terminal app and the Python SDK, with Claude as the model. For another LLM provider, see [Extras](#extras).

**Requirements:**

- Python 3.12
- macOS, Linux or Windows, where the agent's code [is not sandboxed](#windows) unless you use WSL2

### System dependencies

The sandbox that runs agent-generated code shells out to native binaries that `pip` cannot install: `ripgrep` everywhere, plus `bubblewrap` and `socat` on Linux. Windows [needs only Git](#windows). **The TUI detects a missing dependency on first launch and offers to install it for you** — you only need to do this by hand if you're setting things up ahead of time (scripted installs, containers, CI). If you've cloned the repository, `make install-system-dependencies` runs the right command for your platform automatically:

```bash
# macOS
brew install ripgrep

# Linux (Debian/Ubuntu)
sudo apt-get install -y bubblewrap socat ripgrep

# Linux (Fedora)
sudo dnf install -y bubblewrap socat ripgrep

# Linux (Arch)
sudo pacman -S --noconfirm bubblewrap socat ripgrep
```

### Windows

> **On Windows, the agent's code is not sandboxed.** Its commands and notebook cells run as you: they can read, change and delete anything your account can, credentials included, and reach any site. None of the limits under [What the sandbox allows](#what-the-sandbox-allows) apply, `sandbox_allowed_domains` included. The API keys you give OpenDataSci still aren't passed to them, but code could read the file they are saved in.

**We recommend WSL2**, which is Linux and so runs the agent's code in the sandbox:

1. In PowerShell as administrator, run `wsl --install`, then restart if asked. This installs Ubuntu on [WSL2](https://learn.microsoft.com/windows/wsl/install).
2. Open Ubuntu and follow the Linux instructions on this page there, Python 3.12 included.

WSL1 isn't enough: `wsl -l -v` shows which version a distribution uses, and `wsl --set-version <distribution> 2` converts it. Your Windows files are under `/mnt/c/`, but files kept in the Linux home folder are faster to work with.

**To run without a sandbox**, install [Git for Windows](https://git-scm.com/downloads/win) (`winget install --id Git.Git -e`), whose Git Bash runs the agent's commands, then install OpenDataSci as above. Computer use isn't available there.

### What the sandbox allows

The sandbox limits where the agent's code can write, which sites it can reach, and whether it can read common credential locations. It lets the agent work normally otherwise, which includes changing and deleting files in your workspace: see [What the sandbox does not protect](#what-the-sandbox-does-not-protect).

**Network.** Sandboxed code reaches only the domains you allow: by default GitHub, Hugging Face, arXiv and Yahoo Finance (`desktop.sandbox_allowed_domains` in the [config](api/config.md)). When its code needs another site, the agent has to ask you first, naming the domains; once you agree, every command may reach them for the rest of the session. Allowing a site lets code send data to it too, so allow only what the task needs; to allow a domain for good, add it to `sandbox_allowed_domains`. A request to any other site fails, and the agent sees which host was blocked. Packages don't need the network: the agent installs them with `install_from_pypi`, outside the sandbox. The `web_search` and `fetch_url` tools also run outside it: they aren't limited to these domains and don't ask.

**Configured credentials stay outside.** The credentials you give OpenDataSci aren't passed to the sandbox, and it blocks reading [common credential locations](#sandbox-filesystem-access), but not every file that could hold a secret, such as a `.env` in your workspace. Where the agent needs to act as you, a tool outside the sandbox does it: `query_database` for databases, and `fetch_url` for web APIs, which sends the `Authorization` header you set per host in `fetch_url_credentials` (for example a GitHub token for `api.github.com`) and never shows it to the agent.

**Tools work as usual.** Caches (Hugging Face models, PyTorch, pip, Matplotlib) go to `~/.opendatasci/cache`, kept between sessions, so a model downloads once. Git reads a config holding only your name and email, so the agent can commit in the workspace as you, and never waits for a password. Temporary files go to a private session folder.

**Servers you can open.** When the agent starts an app or server for you (Streamlit, Dash, a web page), it says where to open it: `http://127.0.0.1:<port>`. Only that port is shared with your machine, and only while the server runs.

### What the sandbox does not protect

- **Files in your workspace.** The agent can change or delete them (except in `.opendatasci/`, which its commands can't write to). Keep a copy, or use version control, for anything you can't afford to lose.
- **Against running a command you would have refused.** The agent is told to ask for your approval before a command or notebook cell that could disrupt your machine or work, but the model decides when to ask, and nothing checks its decision. [Workers](api/tasks.md) can't ask at all.
- **Against instructions hidden in what the agent reads.** A web page or data file can contain text that steers the model, including into changing files without asking. Take care with content you don't trust.
- **Other files on your machine from being read.** Outside the locations [listed below](#sandbox-filesystem-access), code can read what your user account can.

### Sandbox filesystem access

Sandboxed code can write only inside the active workspace, its session folder and the cache folder. For reads, the sandbox denies every top-level dotfile/dotdir directly under your home directory (`~/.ssh`, `~/.aws`, `~/.config`, `~/.netrc`, `~/.config/gh`, etc.) by naming convention, plus a few macOS-specific credential stores (Keychain, browser/WebKit cookie jars) — not an exhaustive hand-picked list, so it also catches locations that weren't explicitly enumerated. It's a heuristic, not a guarantee: don't rely on it as the sole protection for anything you can't afford to leak. If your Python toolchain (pyenv/uv/rye) happens to live under one of those directories — or, for `~/.opendatasci`, the sandbox's own cache — only the minimal path down to the interpreter (or the cache) itself is left readable — everything else nearby (e.g. a Linux credential keyring next to a `uv`-managed interpreter) stays denied.

### Extras

The package includes the terminal app (`opendatasci`), the desktop agent (`create_desktop_agent`), and OpenAI, OpenAI-compatible servers (e.g. vLLM) included. Every other LLM provider is an extra, as are the AWS and Google Cloud clients and serving over A2A. Combine them freely:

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
| `a2a` | [Serving over A2A](api/a2a.md) |

Without the extra it needs, an LLM provider stops with the command that installs it.

### Python environment

On your own machine, the agent's code runs in a Python environment of its own, created once at `~/.opendatasci/pyenvs/default` with the core data science libraries (pandas, polars, DuckDB, scikit-learn, statsmodels, matplotlib, ...). The first launch sets it up behind a progress bar. The environment lives outside your workspace, so executed code can use it but not alter it. The agent runs it as `python3` in its shell commands, which reach only the [domains you allow](#what-the-sandbox-allows).

The agent can add more with its `install_from_pypi` tool. A short list of trusted, everyday packages (MLflow, LightGBM, spaCy, GeoPandas, Streamlit, ...) install when it needs them; for any other, it asks you first, with the exact version and how many critical and high vulnerabilities are known in it. Only plain PyPI requirements are accepted, as prebuilt wheels, with your API keys withheld from the installer, and the preinstalled libraries keep their versions. The built-in **`python-environment`** skill documents the environment and the installable libraries, including MLflow experiment tracking. This applies on the desktop; an agent served from the cloud runs code in a sandbox that brings its own packages, which the agent can list with `list_python_packages` but not change.

**Deep learning** (PyTorch, JAX, Flax, Transformers, Sentence-Transformers) is off by default because it adds several gigabytes. The first launch asks whether to include it; or set `OPENDATASCI_DEEP_LEARNING=true` (or `deep_learning: true` under `desktop:` in a config file). It is required for the built-in **`deep-learning`** skill. It needs Linux, Windows, or macOS 14+ on Apple Silicon: PyTorch has no wheels for Intel Macs.

**GPUs.** Of the deep-learning frameworks, these can use your GPU:

| | PyTorch | JAX |
|---|---|---|
| Linux and WSL2, NVIDIA | GPU | GPU |
| macOS, Apple Silicon | GPU (`mps`) | CPU: JAX has no maintained plugin for Apple GPUs that works with current versions |
| Windows | CPU: PyPI has no GPU build for Windows; use WSL2 for an NVIDIA GPU | CPU |

**NPUs** run trained models, not training. With deep learning on, the agent can export a model to ONNX and run it on Apple's Neural Engine with ONNX Runtime (macOS), or on an Intel NPU with OpenVINO (Linux and Windows, with [Intel's driver](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html) installed). It installs these libraries when it needs them; the `deep-learning` skill covers how. Neither has been tested on a real NPU yet.

> **Sandboxed code can use your GPU, which exposes the host kernel's GPU driver to it.** This is on by default, whatever packages are installed. On Linux the sandbox bind-mounts the machine's compute device nodes (`/dev/nvidia*` except `nvidia-modeset`, `/dev/dri/renderD*`, `/dev/dxg` for WSL2, and `/dev/accel/*` for NPUs). On macOS it allows Metal, that is opening Apple's GPU driver and the service that compiles shaders, and the Neural Engine, that is its driver and service, which may read the sandbox's temporary folder. This is a materially different risk than the sandbox's filesystem/network isolation: it hands sandboxed code direct access to the GPU driver (GPU drivers have a real CVE history), and there's no GPU-equivalent of the CPU/memory resource limits the sandbox otherwise enforces. Turn it off with `/config` → Sandbox → GPU access, `OPENDATASCI_GPU_ACCESS=false`, or `gpu_access: false` under `desktop:` in a config file. On Windows code isn't sandboxed, so this setting has no effect.

Libraries the agent's code needs (e.g. `yfinance` for the built-in **`finance-yahoo-com`** skill) are not extras: the agent installs them into its own Python environment when needed.

---

## Choosing a provider

OpenDataSci works with every major LLM provider. Choose one by passing a `--config`
file that sets the `provider` field in `OpenDataSciConfig` (see
[`examples/configs/`](../examples/configs/) for an annotated file per provider) —
or leave it unset and the TUI's setup wizard prompts for a choice interactively
on first launch.

| Provider | `provider` value | Default model | Auth |
|----------|-------------------|---------------|------|
| Anthropic *(default)* | `anthropic` | `claude-opus-5-6` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai` | `gpt-6.2-sol` | `OPENAI_API_KEY` |
| AWS Bedrock | `bedrock` | `us.anthropic.claude-opus-5-6` | boto3 credential chain |
| Google Gemini | `gemini` | `gemini-4-hydrogen` | `GOOGLE_API_KEY` |
| Google Vertex AI | `vertexai` | `gemini-4-hydrogen` | Application Default Credentials |
| Azure OpenAI | `azure` | `gpt-6.2-sol` | `AZURE_OPENAI_API_KEY` or service principal |
| Ollama | `ollama` | `qwen3.5:9b` | none (local server) |
| OpenAI-compatible server (e.g. vLLM) | `openai_compatible_server` | `Qwen/Qwen3.5-4B` | none (self-hosted) |

Claude Opus 5.6 requires 30-day data retention, which on Bedrock you may have to turn on for your AWS account. Under zero data retention, set `model` to Claude Opus 5.5 instead (`claude-opus-5-5`, `us.anthropic.claude-opus-5-5`).

Bedrock requires an AWS region (`aws_region`, `OPENDATASCI_AWS_REGION`), which decides where your data is processed. In an EU region (`eu-*`) the defaults are `eu.anthropic.claude-opus-5-5` and `eu.anthropic.claude-haiku-5-5`, as Bedrock has no EU profile for Opus 5.6.

Local providers (`ollama`, `openai_compatible_server`) support **Qwen 3.5 up to Qwen 4** (e.g. `qwen3.5:9b`, `qwen3.5:27b`, `qwen3.8:27b` on Ollama; `Qwen/Qwen3.5-4B` on vLLM). Serve them with tool calling enabled.

### Authentication

=== "Anthropic"

    ```bash
    export ANTHROPIC_API_KEY=sk-ant-...
    opendatasci data.csv
    ```

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY=sk-...
    opendatasci data.csv --config examples/configs/config_openai.yaml
    ```

=== "AWS Bedrock"

    ```bash
    # Long-lived IAM key
    export AWS_ACCESS_KEY_ID=...
    export AWS_SECRET_ACCESS_KEY=...
    export OPENDATASCI_AWS_REGION=us-east-1   # or an EU region, e.g. eu-west-1
    opendatasci data.csv --config examples/configs/config_bedrock.yaml

    # Or use an IAM role / EC2 instance profile — no env vars needed
    ```

=== "Google Gemini"

    ```bash
    export GOOGLE_API_KEY=AIza...
    opendatasci data.csv --config examples/configs/config_gemini.yaml
    ```

=== "Google Vertex AI"

    ```bash
    gcloud auth application-default login
    export GOOGLE_CLOUD_PROJECT=my-project
    export GOOGLE_CLOUD_LOCATION=us-central1
    opendatasci data.csv --config examples/configs/config_vertexai.yaml
    ```

=== "Azure OpenAI"

    ```bash
    export AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com
    export AZURE_OPENAI_API_KEY=...
    opendatasci data.csv --config examples/configs/config_azure.yaml
    ```

=== "Ollama"

    ```bash
    # Start Ollama first: ollama serve
    opendatasci data.csv --config examples/configs/config_ollama.yaml
    ```

=== "OpenAI-compatible server"

    ```bash
    # Start any OpenAI-compatible server first, e.g. vLLM:
    # vllm serve Qwen/Qwen3.5-4B
    opendatasci data.csv --config examples/configs/config_openai_compatible_server.yaml
    ```

---

## TUI quick start

```bash
# Analyse a single file with the default Anthropic provider
opendatasci data.csv

# Load an entire directory of data files
opendatasci ./my-project/

# Change provider/model, and mix providers (heavy primary, lightweight secondary) —
# set provider/model/secondary_provider/secondary_model in the config file instead
opendatasci data.csv --config opendatasci_config.yaml
```

Anything a config file doesn't set — including the colour theme — is picked
interactively by the TUI's setup wizard on first launch, and can be changed
later from `/config` (or `/settings`) without relaunching.

### All TUI options

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | | Path to a YAML config file |
| `--version` | | Print the installed version, then exit |

---

## Key bindings

| Key | Action |
|-----|--------|
| `Ctrl+C` | Stop the running agent turn; press twice while idle to quit |
| `Ctrl+L` | Clear conversation |
| `Escape` | Stop the running agent turn (an open completion popup or pending paste is dismissed first); while idle, focus input box; step back a level in `/config` |
| `Tab` | Cycle `@file` and `/command` completions; go to a pending approval |
| `↑` / `↓` | Navigate input history or completion suggestions |

---

## Themes

Pick a theme in the setup wizard, or switch live any time from `/config` → Display → Theme — no restart required.

| Name | Description |
|------|-------------|
| `dark (colorblind)` | Dark background, colorblind-friendly (built-in default) |
| `dark` | Dark background with muted blue accents |
| `light` | Light background with dark text |
| `light (colorblind)` | Light background, colorblind-friendly |

---

## Python SDK quick start

The Python API is async-first. Every public method that touches the network is a coroutine or an async generator.

### Minimal example

```python
import asyncio
from opendatasci import create_desktop_agent, Invocation


async def main() -> None:
    async with create_desktop_agent("sales.csv") as agent:
        invocation = Invocation.from_text("What is the average revenue by region?")
        async for event in agent.astream(invocation):
            if event.type == "token":
                print(event.content, end="", flush=True)
            elif event.type == "response":
                print()  # newline after final answer


asyncio.run(main())
```

### With a custom provider

```python
from opendatasci import create_desktop_agent, Invocation, OpenDataSciConfig

config = OpenDataSciConfig(
    provider="openai",
    model="gpt-6.2-sol",
    openai_api_key="sk-...",
)

async with create_desktop_agent("data.parquet", config=config) as agent:
    async for event in agent.astream(
        Invocation.from_text("Train a gradient-boosting model on the target column.")
    ):
        ...
```

### Consuming stream events

`agent.astream()` takes a single `Invocation` or a `list[Invocation]` and yields [`AgentStreamEvent`](api/types.md) objects. A list is not multiple separate requests — every item is folded into one turn, producing exactly one response. Each event has a `type`, plus fields of its own (`content`, `task_idx`, ...).

```python
async for event in agent.astream(invocation):
    match event.type:
        case "token":
            # Incremental response text
            print(event.content, end="", flush=True)
        case "reasoning":
            # Reasoning text, from providers that return it (not Claude)
            pass
        case "tool_call":
            print(f"\n[tool] {event.tool}: {event.summary}")
        case "tool_result":
            pass
        case "task_done":
            print(f"\n[worker {event.task_idx}] {'ok' if event.success else 'failed'}")
        case "input_required":
            # Agent needs a choice from the user — resume with resume_with_input()
            choice = input(event.content + " ")
            async for follow_up in agent.resume_with_input(choice):
                pass  # handle follow_up events as usual
        case "approval_required":
            # Agent needs yes/no approval, e.g. to run a command — resume with resume_with_approval()
            answer = input(event.description + " Allow? (y/n): ")
            async for follow_up in agent.resume_with_approval(
                answer.strip().lower().startswith("y")
            ):
                pass  # handle follow_up events as usual
        case "response":
            # Final assembled answer — end of turn
            print()
        case "error":
            print(f"\nError: {event.content}")
```

---

## Configuration file

Pass `--config path/to/file.yaml` to the TUI or use `OpenDataSciConfig.from_yaml()` in the SDK:

```yaml
# opendatasci_config.yaml
provider: anthropic
model: claude-opus-5-6

secondary_provider: openai
secondary_model: gpt-6-luna

worker_timeout_seconds: 300
autocompaction_threshold: 250000

desktop:  # read by the TUI and create_desktop_agent only
  code_exec_timeout: 1800
```

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig.from_yaml("opendatasci_config.yaml")
```

The [example configs](https://github.com/f4roukb/open-data-sci/tree/main/libs/open-data-sci/examples/configs), one per provider, show every field with its default.

---

## Workspace structure

OpenDataSci reads from and writes to a **workspace** — a directory on your machine containing your data files.

```
my-project/
├── data.csv
├── data2.parquet
├── opendatasci/
│   ├── artifacts/            # outputs the agent's code writes
│   └── notebooks/            # notebooks the agent writes in notebook mode (desktop)
└── .opendatasci/            # managed by OpenDataSci
    ├── knowledge/            # dataset profiles and notes, as an OKF bundle (auto-managed)
    └── skills/               # optional — custom skill folders (see below)
```

### MCP tool servers

MCP servers aren't configured per-workspace. Add them either:

- Globally, via `~/.opendatasci/integrations/mcp.json` (also editable live from `/config` → Integrations → MCP Servers in the TUI), using the Cursor/VS Code `mcp.json` convention:

  ```json
  {
    "mcpServers": {
      "my-server": {
        "url": "http://localhost:3000/mcp",
        "type": "http",
        "headers": { "Authorization": "Bearer ..." }
      }
    }
  }
  ```

- Or by setting `desktop.mcp_servers` in `OpenDataSciConfig`.

A server's tools go to the main agent only, unless its `available_to` key is `"workers"` (only the workers it starts) or `"all"` (both).

For the main agent, a server's tools are offered in every agentic mode unless its `modes` key lists the ones to offer them in, e.g. `["computer_use"]`, among `execution`, `plan`, `self_review`, `notebook` and `computer_use`; in the TUI, select the server under `/config` → Integrations → MCP Servers to tick its modes.

Only the `http` and `sse` transports are supported.

### Skills

Create `.opendatasci/skills/` in your workspace and add skill folders in the open [Agent Skills](https://agentskills.io/specification) format (`<name>/SKILL.md`). The agent sees each skill's description and loads the ones it needs as additional expertise. See [Skills](api/skills.md).

---

## Environment variables

| Variable | Description |
|----------|-------------|
| `OPENDATASCI_MODE` | `desktop` (default), on your own machine, or `cloud`, for an agent served to others |
| `OPENDATASCI_PROVIDER` | LLM provider for the primary model (default: `anthropic`) |
| `OPENDATASCI_MODEL` | Primary model identifier (default: provider default) |
| `OPENDATASCI_SECONDARY_PROVIDER` | Provider for the secondary model (default: same as `OPENDATASCI_PROVIDER`) |
| `OPENDATASCI_SECONDARY_MODEL` | Secondary model for lightweight tasks (default: provider default) |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `OPENAI_API_KEY` | OpenAI / OpenAI-compatible server API key |
| `GOOGLE_API_KEY` | Google Gemini API key |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key. If unset, a service principal is used (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`) |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource URL (requests use the v1 GA API, `{endpoint}/openai/v1/`) |
| `OPENDATASCI_AWS_REGION` | AWS region for Bedrock, which requires it. The default models follow it |
| `GOOGLE_CLOUD_PROJECT` | GCP project ID (Vertex AI) |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI region |
| `OPENDATASCI_LLM_SERVER_BASE_URL` | Custom endpoint (Ollama / OpenAI-compatible server) |
| `OPENDATASCI_LLM_SERVER_API_KEY` | API key for an `openai_compatible_server` started with one (e.g. vLLM's `--api-key`) |
| `OPENDATASCI_NAME` | Display name for the agent (default: `Sai`) |
| `OPENDATASCI_MCP_SERVERS` | MCP servers the agent may connect to |
| `OPENDATASCI_DATABASE_CONNECTIONS` | PostgreSQL and MySQL databases a desktop agent may query, as JSON `{"name": "url"}` |
| `OPENDATASCI_SAGEMAKER_PROJECT` | Amazon SageMaker Unified Studio project the agent may run notebooks in, as JSON — see [Remote notebooks](api/remote_notebooks.md) |
| `OPENDATASCI_FETCH_URL_CREDENTIALS` | `Authorization` header `fetch_url` sends to each host, as JSON `{"api.github.com": "Bearer <token>"}` |
| `OPENDATASCI_DISABLED_TOOLS` / `OPENDATASCI_ENABLED_TOOLS` | Built-in tools turned off / on (see [OpenDataSciConfig](api/config.md)) |
| `OPENDATASCI_SKILLS_DIRECTORY` | Path to a directory of custom skill folders, loaded in addition to built-ins |
| `OPENDATASCI_BUILTIN_SKILLS_DIRECTORY` | Override the bundled built-in skills directory |
| `OPENDATASCI_WORKER_TIMEOUT_SECONDS` | Max seconds each worker the agent waits for may run (default: `300`) |
| `OPENDATASCI_AUTOCOMPACTION_THRESHOLD` | Token count at which context is compacted mid-turn (default: `250000`), or earlier if it no longer fits the model |
| `OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT` | Max seconds for one sandbox execution (default: `1800`) |
| `OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT` | Max seconds a notebook cell runs before it is interrupted (default: `1800`) |
| `OPENDATASCI_SANDBOX_ALLOWED_DOMAINS` | Domains sandboxed code may reach without asking, as a JSON list (default: GitHub, Hugging Face, arXiv, Yahoo Finance) |
| `OPENDATASCI_GPU_ACCESS` | Let sandboxed code use the machine's GPU, on Linux (default: `true`) |
| `OPENDATASCI_DEEP_LEARNING` | Include the deep-learning frameworks in the desktop Python environment (default: `false`) |

A `.env` file in the current working directory is loaded automatically on startup.
