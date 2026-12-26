# OpenDataSci

**The open-source data scientist you run on your own infrastructure, with the model you choose.**

Give OpenDataSci your data and a goal, in plain English. It explores, trains and evaluates models, and hands you notebooks, charts and files you can open and check. Use it from your terminal, call it from Python, or deploy it as a multi-tenant service on AWS.

## Why OpenDataSci?

- **Your choice of model** — Anthropic, OpenAI, AWS Bedrock, Google Gemini, Vertex AI, Azure OpenAI, Ollama, or any OpenAI-compatible server (e.g. vLLM). Host both models (primary and secondary) yourself and your prompts and data never go to an LLM provider
- **Your infrastructure** — run it on Linux or macOS, or [on AWS](api/cloud.md) with backends that keep tenants apart. Other stacks can be added by implementing the same interfaces
- **Live notebooks** — on the desktop, the agent runs cells one by one in a sandboxed kernel and saves a standard `.ipynb`; your own edits are kept
- **Knowledge of your data** — a profile and notes for each dataset, saved and read in later sessions
- **Databases without shared passwords** — on the desktop, the agent queries your connections by name and never sees their credentials
- **Sandboxed code execution** — commands and notebook cells run in a sandbox that [limits the files and sites they reach](getting-started.md#what-the-sandbox-allows); they can still [change or delete files in your workspace](getting-started.md#what-the-sandbox-does-not-protect)
- **Your methodology** — built-in data science skills, plus your team's own in the open [Agent Skills](https://agentskills.io/specification) format, in `.opendatasci/skills/`
- **Parallel workers** — independent subtasks (e.g. "compare three models") are split between up to 3 workers at a time
- **Fits into your stack** — connect remote MCP servers, embed the async Python SDK, or [serve the agent over A2A](api/a2a.md) from a web app you own

## Quick links

- [Getting Started](getting-started.md) — installation, providers, first steps
- [API Reference](api/index.md) — full Python SDK documentation
- [GitHub](https://github.com/f4roukb/open-data-sci)

## Quick start

=== "TUI"

    ```bash
    pip install "open-data-sci[anthropic]"
    export ANTHROPIC_API_KEY=sk-ant-...
    opendatasci data.csv
    ```

=== "Python SDK"

    ```bash
    pip install "open-data-sci[anthropic]"
    ```

    ```python
    from opendatasci import create_desktop_agent, Invocation

    async with create_desktop_agent("data.csv") as agent:
        invocation = Invocation.from_text("Summarise this dataset.")
        async for event in agent.astream(invocation):
            if event.type == "token":
                print(event.content, end="", flush=True)
    ```
