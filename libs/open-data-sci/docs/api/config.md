# OpenDataSciConfig

`OpenDataSciConfig` is the single configuration object accepted by `create_desktop_agent` and `Agent`. Every field can be set via:

1. Direct constructor argument
2. Environment variable: `OPENDATASCI_` and the field's name, except the providers' own names for keys and endpoints (see the tables below)
3. `.env` file in the current working directory (loaded automatically)
4. A YAML config file via `OpenDataSciConfig.from_yaml(path)`

## Quick reference

```python
from opendatasci import OpenDataSciConfig

# Defaults — uses Anthropic with claude-opus-5-6
config = OpenDataSciConfig()

# OpenAI
config = OpenDataSciConfig(
    provider="openai",
    model="gpt-6.2-sol",
    openai_api_key="sk-...",
)

# Mixed providers — Anthropic for the primary model, OpenAI for summarisation
config = OpenDataSciConfig(
    provider="anthropic",
    secondary_provider="openai",
    secondary_model="gpt-6-luna",
    openai_api_key="sk-...",
)

# Load from YAML
config = OpenDataSciConfig.from_yaml("opendatasci_config.yaml")
```

## Field reference

### Where the agent runs

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `mode` | `OPENDATASCI_MODE` | `"desktop"` | `"desktop"` on the user's own machine (`create_desktop_agent`, the TUI), `"cloud"` for an agent served to others |

`config.operating_system` is the user's operating system, an `OperatingSystem` (`LINUX`, `MACOS` or `WINDOWS`; WSL2 is `LINUX`), and `None` in cloud mode. It can't be set.

### Model selection

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `provider` | `OPENDATASCI_PROVIDER` | `"anthropic"` | LLM provider for the primary model |
| `model` | `OPENDATASCI_MODEL` | *(provider default)* | Primary model identifier |
| `secondary_provider` | `OPENDATASCI_SECONDARY_PROVIDER` | *(same as `provider`)* | Provider for the secondary model; set it to mix providers |
| `secondary_model` | `OPENDATASCI_SECONDARY_MODEL` | *(provider default)* | Secondary model for lightweight tasks |

### API keys

| Field | Env var | Description |
|-------|---------|-------------|
| `anthropic_api_key` | `ANTHROPIC_API_KEY` | Anthropic API key |
| `openai_api_key` | `OPENAI_API_KEY` | OpenAI API key |
| `google_api_key` | `GOOGLE_API_KEY` | Google Gemini API key |
| `azure_api_key` | `AZURE_OPENAI_API_KEY` | Azure OpenAI API key. If unset, a service principal is used (`AZURE_TENANT_ID`, `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`) |

### Cloud / endpoint settings

| Field | Env var | Description |
|-------|---------|-------------|
| `aws_region` | `OPENDATASCI_AWS_REGION` | AWS region for Bedrock, which requires it. The default models follow it |
| `google_cloud_project` | `GOOGLE_CLOUD_PROJECT` | GCP project ID for Vertex AI |
| `google_cloud_location` | `GOOGLE_CLOUD_LOCATION` | Vertex AI region |
| `azure_endpoint` | `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource endpoint URL. Requests use the v1 GA API (`{endpoint}/openai/v1/`), which takes no dated api-version |
| `llm_server_base_url` | `OPENDATASCI_LLM_SERVER_BASE_URL` | Custom endpoint for Ollama / OpenAI-compatible server. Field default is `None`; if unset, falls back at runtime to `http://localhost:11434` for `ollama` and `http://localhost:8000/v1` for `openai_compatible_server` |
| `llm_server_api_key` | `OPENDATASCI_LLM_SERVER_API_KEY` | API key for an `openai_compatible_server` started with one (e.g. vLLM's `--api-key`). Default `None`, sent as `EMPTY` |

### Agent behaviour

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `name` | `OPENDATASCI_NAME` | `"Sai"` | Agent display name, injected into all system prompts |
| `autocompaction_threshold` | `OPENDATASCI_AUTOCOMPACTION_THRESHOLD` | `250000` | Token count after which the agent's context is compacted mid-turn |
| `worker_timeout_seconds` | `OPENDATASCI_WORKER_TIMEOUT_SECONDS` | `300.0` | Max seconds each worker the agent waits for may run (`null` = no timeout) |

### Skills

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `skills_directory` | `OPENDATASCI_SKILLS_DIRECTORY` | `None` | Path to a directory of custom skill folders (Agent Skills format), loaded in addition to built-ins |
| `builtin_skills_directory` | `OPENDATASCI_BUILTIN_SKILLS_DIRECTORY` | *(bundled)* | Path to the built-in skills directory — override only to replace defaults entirely |

### Tools

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `fetch_url_credentials` | `OPENDATASCI_FETCH_URL_CREDENTIALS` | `{}` | Host pattern (as in `desktop.sandbox_allowed_domains`) → `Authorization` header `fetch_url` sends there, e.g. `{"api.github.com": "Bearer <token>"}`. Sent only to matching hosts, dropped on a redirect to another host, never shown to the agent or the sandbox. Prefer `~/.opendatasci/secrets/api.yaml` |
| `disabled_tools` | `OPENDATASCI_DISABLED_TOOLS` | `[]` | Names of [built-in tools](agent.md#built-in-tools) the agent and its workers are not given; set per tool in the TUI's `/config` > Tools. Disabling `switch_mode` also removes the plan, self-review, notebook and computer-use modes |
| `enabled_tools` | `OPENDATASCI_ENABLED_TOOLS` | `[]` | Names of [built-in tools](agent.md#built-in-tools) kept on even if a release ships them off; a tool whose requirement is missing (e.g. `query_database` without `desktop.database_connections`) is still left out. A tool in neither list is as shipped |

### Desktop

Settings that only the desktop agent has (`create_desktop_agent`, and the TUI), in the `desktop` section, a `DesktopConfig`. An `Agent` you wire yourself ignores them, as it is given its sandbox, MCP servers, ... directly; only its `query_database` tool, when it has a Python environment and a local workspace, reads `database_connections` and `code_exec_timeout`. Their environment variables have no section in their name.

| Field of `desktop` | Env var | Default | Description |
|-------|---------|---------|-------------|
| `code_exec_timeout` | `OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT` | `1800` | Max seconds for a single execution in the desktop sandbox |
| `notebook_cell_timeout` | `OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT` | `1800` | Max seconds a notebook cell runs in the desktop sandbox before it is interrupted |
| `sandbox_allowed_domains` | `OPENDATASCI_SANDBOX_ALLOWED_DOMAINS` | GitHub, Hugging Face, arXiv, Yahoo Finance | Domains desktop sandboxed code may reach without asking: host names, or `*.example.com` for its subdomains (not `example.com` itself). The agent asks the user before reaching any other, for the rest of the session |
| `gpu_access` | `OPENDATASCI_GPU_ACCESS` | `True` | Let desktop sandboxed code use the machine's GPU or NPU (Linux and macOS; on Windows, where code isn't sandboxed, it has no effect); see [GPU access](../guides/sandbox-limits.md#gpu-access) |
| `deep_learning` | `OPENDATASCI_DEEP_LEARNING` | `False` | Include the deep-learning frameworks (PyTorch, JAX, ...) in the desktop Python environment. A large download; the TUI asks on first launch when this is unset |
| `database_connections` | `OPENDATASCI_DATABASE_CONNECTIONS` | `{}` | Name → URL of each PostgreSQL or MySQL database a desktop agent may query with `query_database` (see the [README](https://github.com/f4roukb/open-data-sci/tree/main/libs/open-data-sci#databases)); queries run outside the sandbox and the agent sees only the names |
| `mcp_servers` | `OPENDATASCI_MCP_SERVERS` | `[]` | MCP servers, each available to the main agent only unless its `available_to` is `workers` or `all` (both), and offered in every agentic mode unless its `modes` lists some of them (`execution`, `plan`, `self_review`, `notebook` and `computer_use`); an `Agent` you wire yourself gets them from its `mcp_server_store` ([Deploying on AWS](cloud.md#mcp-servers-s3mcpserverstore)) |

```python
from opendatasci import OpenDataSciConfig
from opendatasci.configs import DesktopConfig

config = OpenDataSciConfig(desktop=DesktopConfig(code_exec_timeout=600, deep_learning=True))
```

---

## Default models per provider

| Provider | Primary model | Secondary model |
|----------|--------------|-----------------|
| `anthropic` | `claude-opus-5-6` | `claude-haiku-5-5` |
| `openai` | `gpt-6.2-sol` | `gpt-6-luna` |
| `bedrock` | `us.anthropic.claude-opus-5-6` | `us.anthropic.claude-haiku-5-5` |
| `gemini` | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
| `vertexai` | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
| `azure` | `gpt-6.2-sol` | `gpt-6-luna` |
| `ollama` | `qwen3.5:9b` | `qwen3.5:9b` |
| `openai_compatible_server` | `Qwen/Qwen3.5-4B` | `Qwen/Qwen3.5-4B` |

`bedrock` requires `aws_region`, which decides where your data is processed. In an EU region (`eu-*`) the defaults are `eu.anthropic.claude-opus-5-5` and `eu.anthropic.claude-haiku-5-5`, as Bedrock has no EU profile for Opus 5.6.

---

## YAML config file

```yaml
# opendatasci_config.yaml
provider: anthropic
model: claude-opus-5-6

secondary_provider: openai
secondary_model: gpt-6-luna

name: Sai

worker_timeout_seconds: 300
autocompaction_threshold: 250000

desktop:
  code_exec_timeout: 1800
  mcp_servers:
    - name: my-server
      url: http://localhost:3000/mcp
```

```python
config = OpenDataSciConfig.from_yaml("opendatasci_config.yaml")
```

Unknown keys in the YAML file are ignored with a warning, so config files written for other versions keep loading; a setting that moved to the `desktop` section is an error saying so. An unknown constructor argument, or an unknown `OPENDATASCI_` name in `.env`, is an error; a misspelled variable in the environment itself is not noticed.

You give API keys and the values of `database_connections` and `fetch_url_credentials` as plain strings; the configuration keeps them as pydantic `SecretStr`, so printing or dumping it doesn't show them. Read one with `config.openai_api_key.get_secret_value()`.

A configuration can't be changed; `config.updated({"provider": "openai"})` returns a validated copy, with the defaults that depend on the provider worked out again. `config.updated({"desktop": {"deep_learning": True}})` changes one setting of the section and keeps its others.

The [example configs](https://github.com/f4roukb/open-data-sci/tree/main/libs/open-data-sci/examples/configs), one per provider, show every field with its default.

---

## MCP servers

Give the agent more tools by connecting it to [MCP](https://modelcontextprotocol.io) servers. A server is remote, at a `url` over `http` (the default) or `sse`, or local, run by a `command`:

```python
from opendatasci import OpenDataSciConfig
from opendatasci.configs import DesktopConfig
from opendatasci.tools import AgentMode, MCPAudience, MCPServerSpec

config = OpenDataSciConfig(
    desktop=DesktopConfig(
        mcp_servers=[
            MCPServerSpec(name="docs", url="http://localhost:3000/mcp", available_to=MCPAudience.ALL),
            MCPServerSpec(
                name="files",
                command="npx",
                args=["-y", "@modelcontextprotocol/server-filesystem", "/home/me/reports"],
                modes=[AgentMode.EXECUTION],
            ),
        ]
    )
)
```

!!! warning "A local server runs as you, outside the sandbox"
    Only add servers you trust. Environment variables and `.env` can't add one.

A server's tools go to the main agent only, unless `available_to` says otherwise. `modes` limits them to some of the agent's modes.

---

## API reference

::: opendatasci.configs.OpenDataSciConfig
    options:
      show_root_heading: true
      show_source: false
      members:
        - from_yaml
        - updated
        - env_name

::: opendatasci.configs.DesktopConfig
    options:
      show_root_heading: true
      show_source: false
      members: false
