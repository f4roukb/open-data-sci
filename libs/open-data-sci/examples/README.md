# Examples

Patterns for working with OpenDataSci across every supported LLM provider, on your desktop and as a service on AWS.

## Prerequisites

- Python 3.12
- An API key or server running for the provider you choose
- The sandbox's [system packages](../docs/get-started/installation.md#system-packages)

```bash
pip install "open-data-sci[anthropic]"  # the terminal app and the SDK, with Claude
pip install "open-data-sci[aws]"        # with Bedrock, and the AWS backends (S3, DynamoDB, AgentCore)
pip install "open-data-sci[gcp]"        # with Vertex AI
```

For the scripts, notebooks and services, the extras named at the top of each are enough.

The agent's code runs in a [Python environment of its own](../docs/guides/python-environment.md). The examples build it the first time you run one, which downloads the data science libraries.

---

## TUI

Full-screen terminal UI — ask questions in plain English, no code required.

| File | Provider | Notes |
|------|----------|-------|
| [`tui/010_tui_anthropic.md`](tui/010_tui_anthropic.md) | Anthropic | Full walkthrough: session flow, slash commands, file attachments, keyboard shortcuts |
| [`tui/011_tui_openai_compatible_server.md`](tui/011_tui_openai_compatible_server.md) | OpenAI-compatible server | Self-hosted, no API key; covers vLLM server setup and local-model tips |
| [`tui/012_tui_bedrock.md`](tui/012_tui_bedrock.md) | AWS Bedrock | Managed inference via IAM; covers credentials, model access, and cross-region IDs |

---

## Batch scripts

Run the agent autonomously — no TUI, no human in the loop. Generates synthetic
sales CSVs, analyses each, and writes plain-text reports to `./reports/`.

| File | Provider |
|------|----------|
| [`scripts/020_script_anthropic.py`](scripts/020_script_anthropic.py) | Anthropic |
| [`scripts/021_script_openai_compatible_server.py`](scripts/021_script_openai_compatible_server.py) | OpenAI-compatible server |
| [`scripts/022_script_bedrock.py`](scripts/022_script_bedrock.py) | AWS Bedrock |

Key pattern (identical across all variants):

```python
async with create_desktop_agent(path, config=config) as agent:
    events = agent.astream(Invocation.from_text(prompt))
    while True:
        async for event in events:
            if event.type == "token":
                print(event.content, end="", flush=True)
            elif event.type == "response":
                final = event.content
        # The agent may pause to ask a question or to have an action approved.
        if await agent.is_approval_required():
            events = agent.resume_with_approval(False)
        elif await agent.is_user_input_required():
            events = agent.resume_with_input("Use your best judgment.")
        else:
            break
```

---

## Serving over HTTP (A2A)

Run the agent as a service: a FastAPI app that mounts the A2A routes from
`create_a2a_routes` and builds a fresh agent per request. They need the `a2a` extra and `pip install fastapi uvicorn`.

| File | What it shows |
|------|---------------|
| [`api/040_fastapi_a2a_local.py`](api/040_fastapi_a2a_local.py) | The app on your machine: one workspace directory per tenant, a `/healthz` route |
| [`api/041_fastapi_a2a_aws.py`](api/041_fastapi_a2a_aws.py) | The same app as a stateless, multi-tenant AWS service: S3 workspace and skills, DynamoDB context, tasks and checkpoints, AgentCore sandbox, Bedrock models |
| [`api/042_a2a_client.py`](api/042_a2a_client.py) | A plain-`httpx` client sending a message and reading the response |

```bash
uvicorn 040_fastapi_a2a_local:app --port 8080     # from examples/api/
python 042_a2a_client.py "What can you do with a CSV file?"
```

See [Serve over A2A](../docs/deploy/a2a.md) and [Deploy on AWS](../docs/deploy/aws.md).

---

## Jupyter notebooks

End-to-end supervised ML: profile a churn dataset, train classifiers, interpret
with SHAP. Uses `AsyncExitStack` to keep the agent alive across cells so each
cell is a follow-up turn in the same conversation.

| File | Provider |
|------|----------|
| [`notebooks/030_notebook_anthropic.ipynb`](notebooks/030_notebook_anthropic.ipynb) | Anthropic |
| [`notebooks/031_notebook_openai_compatible_server.ipynb`](notebooks/031_notebook_openai_compatible_server.ipynb) | OpenAI-compatible server |
| [`notebooks/032_notebook_bedrock.ipynb`](notebooks/032_notebook_bedrock.ipynb) | AWS Bedrock |

---

## Config files

Annotated `OpenDataSciConfig` YAML files. Pass one to the terminal app with `--config`, or load it in Python with `OpenDataSciConfig.from_yaml(path)`.

| File | Provider | Auth |
|------|----------|------|
| [`configs/config_anthropic.yaml`](configs/config_anthropic.yaml) | Anthropic | `ANTHROPIC_API_KEY` |
| [`configs/config_openai.yaml`](configs/config_openai.yaml) | OpenAI | `OPENAI_API_KEY` |
| [`configs/config_bedrock.yaml`](configs/config_bedrock.yaml) | AWS Bedrock | boto3 credential chain |
| [`configs/config_gemini.yaml`](configs/config_gemini.yaml) | Google Gemini (AI Studio) | `GOOGLE_API_KEY` |
| [`configs/config_vertexai.yaml`](configs/config_vertexai.yaml) | Google Vertex AI | Application Default Credentials |
| [`configs/config_azure.yaml`](configs/config_azure.yaml) | Azure OpenAI | `AZURE_OPENAI_API_KEY` or service principal |
| [`configs/config_ollama.yaml`](configs/config_ollama.yaml) | Ollama | *(none — local server)* |
| [`configs/config_openai_compatible_server.yaml`](configs/config_openai_compatible_server.yaml) | OpenAI-compatible server | *(none — local server)* |

Usage:

```bash
opendatasci data.csv --config examples/configs/config_gemini.yaml
opendatasci data.csv --config examples/configs/config_vertexai.yaml
```

See the [full provider list and default models](../README.md#models) for all
supported options.
