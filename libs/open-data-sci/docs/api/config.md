# OpenDataSciConfig

`OpenDataSciConfig` is the single configuration object accepted by `create_agent` and `Agent`. Every field can be set via:

1. Direct constructor argument
2. Environment variable (see the alias column below)
3. `.env` file in the current working directory (loaded automatically)
4. A YAML config file via `OpenDataSciConfig.from_yaml(path)`

## Quick reference

```python
from opendatasci import OpenDataSciConfig

# Defaults — uses Anthropic with claude-sonnet-5-5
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

### Model selection

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `provider` | `PROVIDER` | `"anthropic"` | LLM provider for the primary model |
| `model` | `MODEL` | *(provider default)* | Primary model identifier |
| `secondary_provider` | `SECONDARY_PROVIDER` | `"anthropic"` | Provider for the secondary model — not tied to `provider`; set it explicitly when mixing providers |
| `secondary_model` | `SECONDARY_MODEL` | *(provider default)* | Secondary model for lightweight tasks |

### API keys

| Field | Env var | Description |
|-------|---------|-------------|
| `anthropic_api_key` | `ANTHROPIC_API_KEY` | Anthropic API key |
| `openai_api_key` | `OPENAI_API_KEY` | OpenAI / vLLM API key |
| `google_api_key` | `GOOGLE_API_KEY` | Google Gemini API key |
| `azure_api_key` | `AZURE_OPENAI_API_KEY` | Azure OpenAI API key |

### Cloud / endpoint settings

| Field | Env var | Description |
|-------|---------|-------------|
| `aws_region` | `REGION` | AWS region for Bedrock |
| `google_cloud_project` | `GOOGLE_CLOUD_PROJECT` | GCP project ID for Vertex AI |
| `google_cloud_location` | `GOOGLE_CLOUD_LOCATION` | Vertex AI region |
| `azure_endpoint` | `AZURE_OPENAI_ENDPOINT` | Azure OpenAI resource endpoint URL. Requests use the v1 GA API (`{endpoint}/openai/v1/`), which takes no dated api-version |
| `llm_server_base_url` | `LLM_SERVER_BASE_URL` | Custom endpoint for Ollama / OpenAI-compatible server. Field default is `None`; if unset, falls back at runtime to `http://localhost:11434` for `ollama` and `http://localhost:8000/v1` for `openai_compatible_server` |

### Agent behaviour

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `name` | `NAME` | `"Sai"` | Agent display name, injected into all system prompts |
| `autocompaction_threshold` | `AUTOCOMPACTION_THRESHOLD` | `250000` | Token count after which the agent's context is compacted mid-turn |
| `worker_timeout_seconds` | `WORKER_TIMEOUT_SECONDS` | `300.0` | Max seconds for all spawned workers to finish (`null` = no timeout) |

### Skills

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `skills_directory` | `SKILLS_DIRECTORY` | `None` | Path to a directory of custom skill folders (Agent Skills format), loaded in addition to built-ins |
| `builtin_skills_directory` | `BUILTIN_SKILLS_DIRECTORY` | *(bundled)* | Path to the built-in skills directory — override only to replace defaults entirely |

### Sandbox

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `desktop_code_exec_timeout` | `CODE_EXEC_TIMEOUT` | `1800` | Max seconds for a single execution in the desktop sandbox |
| `enable_image_rendering` | `ENABLE_IMAGE_RENDERING` | `False` | Whether the `render_image` tool is offered to the agent. Set internally by the TUI based on terminal graphics-protocol support — not typically set by hand |
| `opendatasci_mode` | `OPENDATASCI_MODE` | `desktop` | Where OpenDataSci runs: `desktop` (the TUI, a script or a notebook on the user's machine) or `cloud` (served to others). In `desktop` mode `create_agent()` lets agents in the same workspace message each other, runs code in a managed Python environment the agent can extend with `install_python_packages`, and offers the `python-environment` skill. In `cloud` mode none of that exists; the sandbox brings its own packages and the agent lists them with `list_python_libs` |
| `deep_learning` | `DEEP_LEARNING` | `False` | Include the deep-learning frameworks (PyTorch, JAX, ...) in the desktop Python environment, and let sandboxed code use the machine's GPU. A large download; the TUI asks on first launch when this is unset. Desktop mode only |

### MCP

| Field | Env var | Default | Description |
|-------|---------|---------|-------------|
| `mcp_servers` | `MCP_SERVERS` | `[]` | MCP tool server URLs |

---

## Default models per provider

| Provider | Primary model | Secondary model |
|----------|--------------|-----------------|
| `anthropic` | `claude-sonnet-5-5` | `claude-haiku-5-5` |
| `openai` | `gpt-6.2-sol` | `gpt-6-luna` |
| `bedrock` | `us.anthropic.claude-sonnet-5-5` | `us.anthropic.claude-haiku-5-5` |
| `gemini` | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
| `vertexai` | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
| `azure` | `gpt-6.2-sol` | `gpt-6-luna` |
| `ollama` | `qwen3.5:9b` | `qwen3.5:9b` |
| `openai_compatible_server` | `Qwen/Qwen3.5-4B` | `Qwen/Qwen3.5-4B` |

---

## YAML config file

```yaml
# opendatasci_config.yaml
provider: anthropic
model: claude-sonnet-5-5

secondary_provider: openai
secondary_model: gpt-6-luna


name: Sai

worker_timeout_seconds: 600
autocompaction_threshold: 80000
```

```python
config = OpenDataSciConfig.from_yaml("opendatasci_config.yaml")
```

Unknown keys in the YAML file are ignored, so config files written for other versions keep loading.

---

## API reference

::: opendatasci.configs.OpenDataSciConfig
    options:
      show_root_heading: true
      show_source: false
      members:
        - from_yaml
