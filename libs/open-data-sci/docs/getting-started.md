# Getting Started

## Installation

```bash
pip install open-data-sci
```

**Requirements:**

- Python 3.12
- macOS or Linux (Windows is not supported)

### System dependencies

The sandbox that runs agent-generated code shells out to native binaries that `pip` cannot install: `ripgrep` everywhere, plus `bubblewrap` and `socat` on Linux. **The TUI detects a missing dependency on first launch and offers to install it for you** — you only need to do this by hand if you're setting things up ahead of time (scripted installs, containers, CI). If you've cloned the repository, `make install-system-dependencies` runs the right command for your platform automatically:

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

Additionally, install the [GitHub CLI](https://cli.github.com) (`gh`) to use the built-in **`github-com`** skill (the `execute` tool runs it as a shell command for read-oriented GitHub lookups):

```bash
# macOS
brew install gh

# Linux (Debian/Ubuntu)
sudo apt install gh

# Linux (Fedora)
sudo dnf install gh

# Linux (Arch)
sudo pacman -S github-cli
```

`gh` runs unauthenticated inside the sandbox (the sandbox denies read access to `~/.config/gh`, so it can't inherit a host `gh auth login` session) — fine for public read-only lookups, subject to GitHub's unauthenticated rate limits.

### Sandbox filesystem access

Sandboxed code can write only inside the active workspace. For reads, the sandbox denies every top-level dotfile/dotdir directly under your home directory (`~/.ssh`, `~/.aws`, `~/.config`, `~/.netrc`, `~/.config/gh`, etc.) by naming convention, plus a few macOS-specific credential stores (Keychain, browser/WebKit cookie jars) — not an exhaustive hand-picked list, so it also catches locations that weren't explicitly enumerated. It's a heuristic, not a guarantee: don't rely on it as the sole protection for anything you can't afford to leak. If your Python toolchain (pyenv/uv/rye) happens to live under one of those directories, only the minimal path down to the interpreter itself is left readable — everything else nearby (e.g. a Linux credential keyring next to a `uv`-managed interpreter) stays denied.

### Provider extras

The default installation covers Anthropic, OpenAI, Google Gemini (AI Studio), Azure OpenAI, Ollama and OpenAI-compatible servers, and serving over A2A. Two providers need an extra, as their clients are large:

| Extra | Provider |
|-------|----------|
| `open-data-sci[aws]` | AWS Bedrock, and the AWS backends (S3, DynamoDB, AgentCore) |
| `open-data-sci[gcp]` | Google Vertex AI |

### Python environment

On your own machine, the agent's code runs in a Python environment of its own, created once at `~/.opendatasci/pyenvs/default` with the core data science libraries (pandas, polars, DuckDB, scikit-learn, statsmodels, matplotlib, ...). The first launch sets it up behind a progress bar. The environment lives outside your workspace, so executed code can use it but not alter it. The agent runs it as `python3` in its shell commands, which reach no network except GitHub's own hosts (for `gh`).

The agent can add more from an allowlist of trusted packages (MLflow, LightGBM, XGBoost, Optuna, SHAP, ...) with its `install_from_pypi` tool. Only plain PyPI requirements are accepted, installed as prebuilt wheels with your API keys withheld from the installer. The built-in **`python-environment`** skill documents the environment and the installable libraries, including MLflow experiment tracking. This applies on the desktop; an agent served from the cloud runs code in a sandbox that brings its own packages, which the agent can list with `list_python_packages` but not change.

**Deep learning** (PyTorch, JAX, Flax, Transformers, Sentence-Transformers) is off by default because it adds several gigabytes. The first launch asks whether to include it; or set `DEEP_LEARNING=true` (or `deep_learning: true` in a config file). It is required for the built-in **`deep-learning`** skill. It needs Linux, or macOS 14+ on Apple Silicon: PyTorch has no wheels for Intel Macs.

> **GPU access inside the sandbox is opt-in, and it's a real host-kernel exposure.** When the environment contains a deep-learning framework (`torch`, `jax`, `transformers`, `sentence-transformers`), the sandbox bind-mounts the host's accelerator device nodes (`/dev/nvidia*`, `/dev/dri/renderD*`, `/dev/dxg` for WSL2, and `/dev/accel/*` for NPUs on Linux) so those frameworks can actually use the hardware — otherwise sandboxed code has no path to accelerator hardware at all. This is a materially different risk than the sandbox's filesystem/network isolation: it hands sandboxed code direct `ioctl` access to the host kernel's GPU driver (GPU driver ioctl surfaces have a real CVE history), and there's no GPU-equivalent of the CPU/memory resource limits the sandbox otherwise enforces. A warning is logged whenever this activates. See the module docstring in `opendatasci/sandbox/desktop.py` for the full detail — deep learning on macOS runs on CPU only, with no accelerator passthrough. Leave deep learning off to disable this entirely.

Libraries the agent's code needs (e.g. `yfinance` for the built-in **`finance-yahoo-com`** skill) are not extras: the agent installs them into its own Python environment when needed. Combine extras freely:

```bash
pip install "open-data-sci[aws,gcp]"
```

---

## Choosing a provider

OpenDataSci works with every major LLM provider. Choose one by passing a `--config`
file that sets the `provider` field in `OpenDataSciConfig` (see
[`examples/configs/`](../examples/configs/) for an annotated file per provider) —
or leave it unset and the TUI's setup wizard prompts for a choice interactively
on first launch.

| Provider | `provider` value | Default model | Auth |
|----------|-------------------|---------------|------|
| Anthropic *(default)* | `anthropic` | `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai` | `gpt-6.2-sol` | `OPENAI_API_KEY` |
| AWS Bedrock | `bedrock` | `us.anthropic.claude-sonnet-5-5` | boto3 credential chain |
| Google Gemini | `gemini` | `gemini-4-hydrogen` | `GOOGLE_API_KEY` |
| Google Vertex AI | `vertexai` | `gemini-4-hydrogen` | Application Default Credentials |
| Azure OpenAI | `azure` | `gpt-6.2-sol` | `AZURE_OPENAI_API_KEY` or service principal |
| Ollama | `ollama` | `qwen3.5:9b` | none (local server) |
| OpenAI-compatible server (e.g. vLLM) | `openai_compatible_server` | `Qwen/Qwen3.5-4B` | none (self-hosted) |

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
    export REGION=us-east-1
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
| `Ctrl+C` | Stop the running agent turn; press again while idle to quit |
| `Ctrl+L` | Clear conversation |
| `Escape` | Focus input box; step back a level in `/config` |
| `Tab` | Cycle `@file` and `/command` completions |
| `↑` / `↓` | Navigate input history or completion suggestions |

---

## Themes

Pick a theme in the setup wizard, or switch live any time from `/config` → Display → Theme — no restart required.

| Name | Description |
|------|-------------|
| `dark (colorblind)` | Dark background, Okabe-Ito colour-blind safe palette (built-in default) |
| `dark` | Dark background with muted blue accents |
| `light` | Light background with dark text |
| `light (colorblind)` | Light background, Okabe-Ito colour-blind safe palette |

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
    async for event in agent.astream(Invocation.from_text("Train a gradient-boosting model on the target column.")):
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
            print(f"\n[tool] {event.content}")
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
            async for follow_up in agent.resume_with_approval(answer.strip().lower().startswith("y")):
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
model: claude-sonnet-5-5

secondary_provider: openai
secondary_model: gpt-6-luna

worker_timeout_seconds: 300
autocompaction_threshold: 250000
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

- Or by setting `mcp_servers` directly in `OpenDataSciConfig`.

A server is enabled in every agentic mode unless one of its `enable_in_execution_mode`, `enable_in_plan_mode`, `enable_in_self_review_mode`, `enable_in_notebook_mode` or `enable_in_computer_use_mode` keys is `false`; in the TUI, select the server under `/config` → Integrations → MCP Servers to tick its modes.

Only the `http` and `sse` transports are supported.

### Skills

Create `.opendatasci/skills/` in your workspace and add skill folders in the open [Agent Skills](https://agentskills.io/specification) format (`<name>/SKILL.md`). The agent sees each skill's description and loads the ones it needs as additional expertise. See [Skills](api/skills.md).

---

## Environment variables

| Variable | Description |
|----------|-------------|
| `PROVIDER` | LLM provider for the primary model (default: `anthropic`) |
| `MODEL` | Primary model identifier (default: provider default) |
| `SECONDARY_PROVIDER` | Provider for the secondary model (default: `anthropic`) |
| `SECONDARY_MODEL` | Secondary model for lightweight tasks (default: provider default) |
| `ANTHROPIC_API_KEY` | Anthropic API key |
| `OPENAI_API_KEY` | OpenAI / OpenAI-compatible server API key |
| `GOOGLE_API_KEY` | Google Gemini API key |
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key. If unset, a service principal is used (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`) |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource URL (requests use the v1 GA API, `{endpoint}/openai/v1/`) |
| `REGION` | Cloud region (Bedrock, default: `us-east-1`) |
| `GOOGLE_CLOUD_PROJECT` | GCP project ID (Vertex AI) |
| `GOOGLE_CLOUD_LOCATION` | Vertex AI region |
| `LLM_SERVER_BASE_URL` | Custom endpoint (Ollama / OpenAI-compatible server) |
| `NAME` | Display name for the agent (default: `Sai`) |
| `MCP_SERVERS` | MCP servers the agent may connect to |
| `DATABASE_CONNECTIONS` | Databases a desktop agent may query, as JSON `{"name": "sqlalchemy-url"}` |
| `DISABLED_TOOLS` / `ENABLED_TOOLS` | Built-in tools turned off / on (see [OpenDataSciConfig](api/config.md)) |
| `SKILLS_DIRECTORY` | Path to a directory of custom skill folders, loaded in addition to built-ins |
| `BUILTIN_SKILLS_DIRECTORY` | Override the bundled built-in skills directory |
| `WORKER_TIMEOUT_SECONDS` | Max seconds to wait for spawned workers to finish (default: `300`) |
| `AUTOCOMPACTION_THRESHOLD` | Token count at which context is compacted mid-turn (default: `250000`) |
| `CODE_EXEC_TIMEOUT` | Max seconds for one sandbox execution (default: `1800`) |
| `NOTEBOOK_CELL_TIMEOUT` | Max seconds a notebook cell runs before it is interrupted (default: `1800`) |
| `DEEP_LEARNING` | Include the deep-learning frameworks in the desktop Python environment (default: `false`) |

A `.env` file in the current working directory is loaded automatically on startup.
