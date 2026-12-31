# OpenDataSci

**The open-source data scientist you run on your own infrastructure, with the model you choose.**

Give OpenDataSci your data and a goal, in plain English. It explores, trains and evaluates models, and hands you notebooks, charts and files you can open and check.

These docs cover the **Python SDK**: running the agent from your own code, adapting it, and serving it to others.

```python
from opendatasci import Invocation, create_desktop_agent

async with create_desktop_agent("sales.csv") as agent:
    async for event in agent.astream(Invocation.from_text("What drives revenue?")):
        if event.type == "token":
            print(event.content, end="", flush=True)
```

Prefer to chat with it? The package also has a terminal app: run `opendatasci sales.csv` and follow the [README](https://github.com/f4roukb/open-data-sci/blob/main/libs/open-data-sci/README.md).

## Where to start

| You want to | Read |
|---|---|
| Install it | [Installation](get-started/installation.md) |
| Run a first analysis from Python | [Quickstart](get-started/quickstart.md) |
| Show the agent's work in your own app | [Events](guides/events.md) |
| Choose a model or provider | [Models and providers](guides/models.md) |
| Know what the agent's code can reach | [Sandbox limits](guides/sandbox-limits.md) |
| Teach it your team's methods | [Skills](guides/skills.md) |
| Serve it to other agents or users | [Serve over A2A](deploy/a2a.md), [Keep tenants apart](deploy/tenants.md), [Deploy on AWS](deploy/aws.md) |

## What you get

- **Your choice of model.** Anthropic, OpenAI, AWS Bedrock, Google Gemini, Vertex AI, Azure OpenAI, Ollama, or any OpenAI-compatible server. Host both models (primary and secondary) yourself and your prompts and data never go to an LLM provider.
- **Typed events.** The agent streams its answer, tool calls, questions and errors as typed objects you can show or serialise.
- **You stay in charge.** The agent can pause to ask a question or to have an action approved, and carries on with your answer.
- **Sandboxed code, on Linux and macOS.** Commands and notebook cells run in a sandbox that [limits the files and sites they reach](guides/sandbox-limits.md). They can still change or delete files in your workspace.
- **Knowledge of your data.** The agent keeps a profile and notes for each dataset, and reads them in later sessions.
- **Replaceable parts.** Storage, code execution and memory sit behind interfaces, with desktop and [AWS](deploy/aws.md) implementations. [Write your own](deploy/own-backend.md) for another stack.

## What is public

The public API is the names in the `__all__` of the modules these docs import from. Moving, renaming or removing one is a breaking change, announced in the [changelog](https://github.com/f4roukb/open-data-sci/blob/main/CHANGELOG.md). Everything else is internal and may change in any release.
