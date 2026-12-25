# OpenDataSci

**OpenDataSci** is a production-grade AI agent for data science and machine learning. Point it at a CSV, Parquet, Excel, or any other data file and ask questions in plain English — it writes and runs code in an isolated sandbox, and returns answers, charts, and models.

## Key features

- **Conversational analysis** — multi-turn sessions with full context; follow-up questions build on previous answers
- **Sandboxed code execution** — every command, Python included, runs in an isolated sandbox; no side-effects to your environment
- **Concurrent workers** — complex tasks (e.g. "compare five models") are split across concurrent sub-agents automatically
- **Every major LLM provider** — Anthropic, OpenAI, AWS Bedrock, Google Gemini, Vertex AI, Azure OpenAI, Ollama, and any OpenAI-compatible server (e.g. vLLM)
- **Adaptive thinking** — long-horizon reasoning via Anthropic and Bedrock's adaptive-thinking mode
- **Skills system** — add skill folders in the open [Agent Skills](https://agentskills.io/specification) format to `.opendatasci/skills/` to inject domain methodology, or have the agent write them
- **MCP tool servers** — connect the agent to external tool servers from the TUI's `/config` panel or the SDK's config
- **Desktop and AWS cloud** — every stateful dependency sits behind an interface with desktop and AWS implementations
- **A2A** — serve the agent to other agents from a web app you own

## Quick links

- [Getting Started](getting-started.md) — installation, providers, first steps
- [API Reference](api/index.md) — full Python SDK documentation
- [GitHub](https://github.com/f4roukb/open-data-sci)

## Quick start

=== "TUI"

    ```bash
    pip install "open-data-sci[tui]"
    export ANTHROPIC_API_KEY=sk-ant-...
    opendatasci data.csv
    ```

=== "Python SDK"

    ```bash
    pip install "open-data-sci[desktop,anthropic]"
    ```

    ```python
    from opendatasci import create_desktop_agent, Invocation

    async with create_desktop_agent("data.csv") as agent:
        invocation = Invocation.from_text("Summarise this dataset.")
        async for event in agent.astream(invocation):
            if event.type == "token":
                print(event.content, end="", flush=True)
    ```
