# Models and providers

The agent uses two models: a **primary** one that does the work, and a **secondary** one for lightweight tasks such as summaries. Choose a provider, and each model has a default:

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig(provider="openai")
```

Or choose the models too, from two providers if you like:

```python
from opendatasci import OpenDataSciConfig

config = OpenDataSciConfig(
    provider="anthropic",
    model="claude-opus-5-6",
    secondary_provider="openai",
    secondary_model="gpt-6-luna",
)
```

Workers use the primary model.

## Providers

Each provider needs its [extra](../get-started/installation.md#extras) installed, and its [credentials](#credentials).

| `provider` | | Primary model | Secondary model |
|---|---|---|---|
| `anthropic` *(default)* | Anthropic | `claude-opus-5-6` | `claude-haiku-5-5` |
| `openai` | OpenAI | `gpt-6.2-sol` | `gpt-6-luna` |
| `bedrock` | AWS Bedrock | `us.anthropic.claude-opus-5-6` | `us.anthropic.claude-haiku-5-5` |
| `gemini` | Google Gemini | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
| `vertexai` | Google Vertex AI | `gemini-4-hydrogen` | `gemini-3.5-flash-lite` |
| `azure` | Azure OpenAI | `gpt-6.2-sol` | `gpt-6-luna` |
| `ollama` | Ollama | `qwen3.5:9b` | `qwen3.5:9b` |
| `openai_compatible_server` | Your own server, e.g. vLLM | `Qwen/Qwen3.5-4B` | `Qwen/Qwen3.5-4B` |

### Where Bedrock processes your data

The AWS region decides, so Bedrock has no default one. In an EU region (`eu-*`), the default models are `eu.anthropic.claude-opus-5-5` and `eu.anthropic.claude-haiku-5-5`, which stay in the EU. Bedrock has no EU profile for Opus 5.6.

### Data retention with Claude Opus 5.6

Claude Opus 5.6 requires 30-day data retention, which on Bedrock you may have to turn on for your AWS account. Under zero data retention, set `model` to Claude Opus 5.5 (`claude-opus-5-5`, or `us.anthropic.claude-opus-5-5` on Bedrock).

### Models you host

With `ollama` and `openai_compatible_server`, use **Qwen 3.5 up to Qwen 4**, such as `qwen3.5:27b` on Ollama or `Qwen/Qwen3.5-4B` on vLLM. Serve them with tool calling enabled.

## Credentials

Set these in the environment or in a `.env` file, or pass the matching [setting](settings.md#credentials-and-endpoints).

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

=== "Azure service principal"

    ```bash
    # Instead of a key
    export AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com
    export AZURE_TENANT_ID=...
    export AZURE_CLIENT_ID=...
    export AZURE_CLIENT_SECRET=...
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

## Reference

::: opendatasci.models.Provider
