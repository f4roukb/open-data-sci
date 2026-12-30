# Models and providers

The agent uses two models: a **primary** one that does the work, and a **secondary** one for lightweight tasks such as summaries. Choose them in the [settings](../api/config.md#model-selection):

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig(
    provider="anthropic",
    secondary_provider="openai",  # defaults to the primary's provider
    secondary_model="gpt-6-luna",
)
```

A provider needs its [extra](../get-started/installation.md#extras) installed, and its credentials.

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

## Credentials

Set these in the environment or in a `.env` file, or pass the matching [setting](../api/config.md#api-keys).

=== "Anthropic"

    ```bash
    export ANTHROPIC_API_KEY=sk-ant-...
    ```

=== "OpenAI"

    ```bash
    export OPENAI_API_KEY=sk-...
    ```

=== "AWS Bedrock"

    ```bash
    export OPENDATASCI_AWS_REGION=us-east-1   # or an EU region, e.g. eu-west-1

    # Any credentials boto3 finds: an IAM role, a profile, or a key in the environment
    export AWS_ACCESS_KEY_ID=...
    export AWS_SECRET_ACCESS_KEY=...
    ```

=== "Google Gemini"

    ```bash
    export GOOGLE_API_KEY=AIza...
    ```

=== "Google Vertex AI"

    ```bash
    gcloud auth application-default login
    export GOOGLE_CLOUD_PROJECT=my-project
    export GOOGLE_CLOUD_LOCATION=us-central1
    ```

=== "Azure OpenAI"

    ```bash
    export AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com
    export AZURE_OPENAI_API_KEY=...
    ```

=== "Ollama"

    ```bash
    ollama serve   # reached at http://localhost:11434 unless you set the URL
    export OPENDATASCI_LLM_SERVER_BASE_URL=http://gpu-box:11434
    ```

=== "OpenAI-compatible server"

    ```bash
    vllm serve Qwen/Qwen3.5-4B   # reached at http://localhost:8000/v1 unless you set the URL
    export OPENDATASCI_LLM_SERVER_BASE_URL=http://gpu-box:8000/v1
    export OPENDATASCI_LLM_SERVER_API_KEY=...   # if the server needs one
    ```
