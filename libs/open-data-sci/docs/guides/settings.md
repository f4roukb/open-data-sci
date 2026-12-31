# Settings

An `OpenDataSciConfig` holds every setting. Pass it when you [create an agent](create-an-agent.md):

```python
from opendatasci import OpenDataSciConfig, create_desktop_agent

config = OpenDataSciConfig(provider="openai", worker_timeout_seconds=600)

async with create_desktop_agent("sales.csv", config=config) as agent:
    ...
```

Every setting has a default. All you must provide is your model provider's [credentials](models.md#credentials).

## Where settings come from

For each setting, the first of these that has it wins:

1. An argument, or a [YAML file](#use-a-yaml-file) you load
2. An environment variable
3. A `.env` file in the directory you run from
4. The default

A setting's variable is `OPENDATASCI_` and its name in capitals: `OPENDATASCI_MODEL` sets `model`. The exceptions are credentials and endpoints, which keep their provider's own names, such as `OPENAI_API_KEY`, and the two `DESKTOP` timeouts. The [tables](#all-settings) have them all, and `OpenDataSciConfig.env_name("openai_api_key")` tells you one.

Write lists and mappings as JSON:

```bash
export OPENDATASCI_MODEL=claude-opus-5-6
export OPENDATASCI_DISABLED_TOOLS='["web_search", "fetch_url"]'
```

## Desktop settings

The settings that only a desktop agent has are in the `desktop` section, a `DesktopConfig`:

```python
from opendatasci import OpenDataSciConfig
from opendatasci.configs import DesktopConfig

config = OpenDataSciConfig(
    desktop=DesktopConfig(deep_learning=True, code_exec_timeout=3600)
)
```

Their environment variables don't mention the section: `OPENDATASCI_DEEP_LEARNING`.

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) is given its sandbox, Python environment and MCP servers directly, so it doesn't take them from this section.

## Use a YAML file

```yaml
# opendatasci.yaml
provider: anthropic
secondary_provider: openai

desktop:
  code_exec_timeout: 3600
  mcp_servers:
    - name: docs
      url: http://localhost:3000/mcp
```

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig.from_yaml("opendatasci.yaml")
```

The [example files](https://github.com/f4roukb/open-data-sci/tree/main/libs/open-data-sci/examples/configs), one per provider, list every setting. Keep secrets in the environment rather than in the file.

## Change a configuration

A configuration can't be modified. `updated` returns a new one:

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig(provider="openai")
config = config.updated(
    {"provider": "gemini", "desktop": {"gpu_access": False}}
)
```

Settings you didn't choose follow the change: here, the models become Gemini's defaults. In `desktop`, only the settings you name change.

## Misspelled settings

| Where | What happens |
|---|---|
| An argument, or an `OPENDATASCI_` name in `.env` | An error |
| A YAML file | Ignored, with a warning in the log, so that files written for other versions still load |
| An environment variable | Ignored |

## Secrets

Give API keys, database URLs and `fetch_url_credentials` as plain strings. The configuration hides them when it is printed or dumped. To read one, use `config.openai_api_key.get_secret_value()`.

## All settings

### Models

See [Models and providers](models.md).

| Setting | Variable | Default | |
|---|---|---|---|
| `provider` | `OPENDATASCI_PROVIDER` | `anthropic` | The primary model's provider |
| `model` | `OPENDATASCI_MODEL` | the provider's | The primary model, which does the work |
| `secondary_provider` | `OPENDATASCI_SECONDARY_PROVIDER` | same as `provider` | The secondary model's provider |
| `secondary_model` | `OPENDATASCI_SECONDARY_MODEL` | the provider's | The secondary model, for lightweight tasks |

### Credentials and endpoints

Set those of the providers you use.

| Setting | Variable | |
|---|---|---|
| `anthropic_api_key` | `ANTHROPIC_API_KEY` | Anthropic API key |
| `openai_api_key` | `OPENAI_API_KEY` | OpenAI API key |
| `google_api_key` | `GOOGLE_API_KEY` | Google Gemini API key |
| `azure_api_key` | `AZURE_OPENAI_API_KEY` | Azure OpenAI API key, unless you use a service principal |
| `azure_endpoint` | `AZURE_OPENAI_ENDPOINT` | URL of the Azure OpenAI resource |
| `aws_region` | `OPENDATASCI_AWS_REGION` | Region for Bedrock |
| `google_cloud_project` | `GOOGLE_CLOUD_PROJECT` | Project for Vertex AI |
| `google_cloud_location` | `GOOGLE_CLOUD_LOCATION` | Region for Vertex AI |
| `llm_server_base_url` | `OPENDATASCI_LLM_SERVER_BASE_URL` | URL of your Ollama or OpenAI-compatible server |
| `llm_server_api_key` | `OPENDATASCI_LLM_SERVER_API_KEY` | Key of your OpenAI-compatible server, if it needs one |

### Agent

| Setting | Variable | Default | |
|---|---|---|---|
| `name` | `OPENDATASCI_NAME` | `Sai` | What the agent calls itself |
| `mode` | `OPENDATASCI_MODE` | `desktop` | `desktop` on the user's own machine, `cloud` for an agent [served to others](../api/cloud.md) |
| `autocompaction_threshold` | `OPENDATASCI_AUTOCOMPACTION_THRESHOLD` | `250000` | Tokens of context after which the agent summarises the earlier steps of its turn |
| `worker_timeout_seconds` | `OPENDATASCI_WORKER_TIMEOUT_SECONDS` | `300` | How long the agent waits for each [worker](../api/tasks.md). `None` for no limit |

### Tools and skills

| Setting | Variable | Default | |
|---|---|---|---|
| `disabled_tools` | `OPENDATASCI_DISABLED_TOOLS` | `[]` | [Built-in tools](tools.md#turn-tools-off) to take away |
| `enabled_tools` | `OPENDATASCI_ENABLED_TOOLS` | `[]` | [Built-in tools](tools.md#turn-tools-off) to keep if a later version turns them off by default |
| `fetch_url_credentials` | `OPENDATASCI_FETCH_URL_CREDENTIALS` | `{}` | Credentials for [private web APIs](tools.md#give-access-to-a-private-api), by host |
| `skills_directory` | `OPENDATASCI_SKILLS_DIRECTORY` | none | A folder of your own [skills](../api/skills.md), added to the built-in ones |
| `builtin_skills_directory` | `OPENDATASCI_BUILTIN_SKILLS_DIRECTORY` | the package's | A folder that replaces the built-in skills |

### Desktop

These go in the `desktop` section.

| Setting | Variable | Default | |
|---|---|---|---|
| `code_exec_timeout` | `OPENDATASCI_DESKTOP_CODE_EXEC_TIMEOUT` | `1800` | Seconds a command may run |
| `notebook_cell_timeout` | `OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT` | `1800` | Seconds a notebook cell may run |
| `sandbox_allowed_domains` | `OPENDATASCI_SANDBOX_ALLOWED_DOMAINS` | GitHub, Hugging Face, arXiv, Yahoo Finance | Sites that code may reach [without asking](sandbox-limits.md#network): `example.com`, or `*.example.com` for its subdomains |
| `gpu_access` | `OPENDATASCI_GPU_ACCESS` | `True` | Whether sandboxed code may use the [GPU](sandbox-limits.md#gpu-access) |
| `deep_learning` | `OPENDATASCI_DEEP_LEARNING` | `False` | Whether the [Python environment](python-environment.md) has PyTorch, JAX and the like. A large download |
| `database_connections` | `OPENDATASCI_DATABASE_CONNECTIONS` | `{}` | PostgreSQL and MySQL [databases](databases.md) the agent may query: name to URL |
| `mcp_servers` | `OPENDATASCI_MCP_SERVERS` | `[]` | [MCP servers](mcp-servers.md) the agent may use |

## Reference

The attributes of both classes are the settings above.

::: opendatasci.OpenDataSciConfig
    options:
      show_docstring_attributes: false
      inherited_members: true
      members:
        - from_yaml
        - updated
        - env_name
        - operating_system

::: opendatasci.configs.DesktopConfig
    options:
      show_docstring_attributes: false
      members: false

::: opendatasci.configs.OpenDataSciMode

::: opendatasci.configs.OperatingSystem
