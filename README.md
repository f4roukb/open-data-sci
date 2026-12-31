<div align="center">
  <img src="resources/logo/logo-light.png" alt="OpenDataSci" width="70%" />
</div>

<div align="center">

[![CI](https://github.com/f4roukb/open-data-sci/actions/workflows/continuous-integration.yaml/badge.svg)](https://github.com/f4roukb/open-data-sci/actions/workflows/continuous-integration.yaml)
[![PyPI version](https://img.shields.io/pypi/v/open-data-sci.svg)](https://pypi.org/project/open-data-sci/)
[![Python versions](https://img.shields.io/pypi/pyversions/open-data-sci.svg)](https://pypi.org/project/open-data-sci/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![GitHub release](https://img.shields.io/github/v/release/f4roukb/open-data-sci.svg)](https://github.com/f4roukb/open-data-sci/releases)

</div>

**The open-source data scientist you run on your own infrastructure, with the model you choose.**

Give OpenDataSci your data and a goal. It explores, engineers features, trains and evaluates models, and hands you notebooks, charts and files you can open and check. Use it from your terminal, call it from Python, or deploy it as a multi-tenant service in your AWS account.

- **Your model.** Anthropic, OpenAI, Gemini, Bedrock, Vertex AI, Azure, or a model you host yourself.
- **Your infrastructure.** Linux, macOS, Windows or AWS, under the MIT license.
- **Made for data work.** Live notebooks, dataset profiles, database queries and a ready-made Python environment.

One instruction and no further guidance took it to the **top 30% of 3,000+ teams** in a live Kaggle competition ([details](#benchmark)).

```bash
pip install "open-data-sci[anthropic]"
opendatasci data.csv
```

A setup wizard handles the rest. For another provider, see [Extras](libs/open-data-sci/README.md#extras).

<div align="center">
  <img src="resources/demo/demo_v0.4.0.webp" alt="OpenDataSci v0.4.0 demo" width="95%" />
</div>

---

## Contents

- [Why OpenDataSci?](#why-opendatasci)
- [What it does](#what-it-does)
- [Benchmark](#benchmark)
- [Supported LLM providers](#supported-llm-providers)
- [Desktop and AWS cloud](#desktop-and-aws-cloud)
- [Ready-made Python environment](#ready-made-python-environment)
- [Documentation](#documentation)
- [Setup](#setup)
- [Examples](#examples)
- [For Data Scientists](#for-data-scientists)

---

## Why OpenDataSci?

General coding agents can write a pandas script. OpenDataSci is built around what comes before and after the script: knowing the data, running the experiments, and working where your data is allowed to be.

| You need to | OpenDataSci |
|--|--|
| **Choose where your data goes** | Runs on your machine or in your AWS account, with the LLM provider you pick. Host both models (primary and secondary) yourself and your prompts and data never go to an LLM provider |
| **Work in notebooks** | Runs cells one by one in a live, sandboxed kernel and saves a standard `.ipynb` with its outputs. If you edit the notebook meanwhile, your changes are kept |
| **Stop re-explaining your data** | Saves a profile and notes for each dataset as Markdown files in your workspace, and reads them in later sessions |
| **Query a database without sharing its password** | The agent sees connection names, never URLs or passwords. Results are saved as Parquet, ready to analyse |
| **Limit what generated code can reach** | Commands and notebook cells run in a sandbox that blocks writes outside your workspace (apart from temporary files and caches) and sites you haven't allowed. Not on Windows, where [code isn't sandboxed](libs/open-data-sci/docs/get-started/installation.md#windows) unless you use WSL2. They can still change or delete files in the workspace, so [keep a copy of your data](libs/open-data-sci/docs/guides/sandbox-limits.md#what-the-sandbox-does-not-protect) |
| **Build it into your product** | An async Python SDK with typed streaming events, [A2A](https://a2a-protocol.org) routes that mount into your own web app, and AWS backends that keep tenants apart |

---

## What it does

| | |
|--|--|
| **Full workflow** | Exploration, cleaning, feature engineering, modelling, evaluation, visualisation and reporting |
| **Planning and self-review** | Plans multi-step work, and can step back to critique its methods and results before reporting them |
| **Parallel workers** | Splits independent subtasks between up to 3 workers at a time. Long work runs in the background, and the agent picks up the results when they are ready |
| **Agents that coordinate** | Agents working in the same workspace can find and message each other, for example to agree who edits what |
| **Methodology built in** | 12 skills, covering statistics, machine learning, AutoML, deep learning, quantitative analysis, competitions, and sources such as arXiv, Hugging Face and Kaggle. Add your team's own in the open [Agent Skills](https://agentskills.io/specification) format, or have the agent write them |
| **Research** | Looks up papers, docs and changelogs on the web mid-analysis |
| **Deep learning on your GPU** | PyTorch on NVIDIA and Apple Silicon GPUs, and JAX on NVIDIA GPUs (on Windows, through WSL2) |
| **Apps and dashboards** | Builds a Streamlit or Dash app and starts it for you to open in your browser |
| **Your tools** | Connects to [MCP](https://modelcontextprotocol.io) servers, remote or run on your machine, for the agent, its workers or both |
| **Computer use** | Opens its work in your apps (e.g., a notebook in VS Code) and looks at your screen, when you ask it to or approve it |
| **Steer it as it works** | Can ask you questions along the way, takes new messages while it works, and carries on an earlier conversation with `/resume` (until your machine restarts) |

Everything here works on the desktop, except computer use on Windows. On AWS, the agent has no notebooks, database queries, web research, apps, GPU, computer use, local MCP servers or messaging between agents, and has the `data-science`, `machine-learning` and `quantitative-analysis` skills plus your own.

---

## Benchmark

**OpenDataSci v0.1.0 scored AUC 0.95069, a top-30% finish among 3,000+ teams** in [Kaggle Playground Series S6E5](https://www.kaggle.com/competitions/playground-series-s6e5/leaderboard?tab=public&search=farouk+boukil).

The task was to predict whether an F1 driver will pit on the next lap: a rare event that depends on many interacting variables and careful handling of time.

OpenDataSci got the zipped data and one instruction: try to win the competition. With no domain hints, prompt tuning or human guidance, it explored the data, engineered features, tuned models, built ensembles and created a submission.

For comparison, the winner scored 0.95503 over 195 submissions ([writeup](https://www.kaggle.com/competitions/playground-series-s6e5/writeups/1st-place-by-the-skin-of-my-teeth)).

This is one run in one competition, not a comparison with other agents.

---

## Supported LLM providers

Use the provider you already have, stay within your compliance boundary, or keep costs low with a local model.

- Anthropic
- OpenAI
- AWS Bedrock
- Google Gemini (AI Studio)
- Google Vertex AI
- Azure OpenAI
- Ollama (local)
- OpenAI-compatible servers (e.g., vLLM server)

You can also mix providers in one session: one model for the main work, another for lightweight tasks like summarisation.

---

## Desktop and AWS cloud

The same agent runs on your desktop and as a stateless, multi-tenant service on AWS.

- **On the desktop**, one command or one SDK call sets everything up: a sandbox, a Python environment and storage in your workspace.
- **On AWS**, files and skills live in S3, conversations, dataset knowledge and background tasks in DynamoDB, and code runs in Bedrock AgentCore. Any replica can serve any request. Records are partitioned by tenant, and each tenant's files and code can use an IAM role of its own.
- **On another stack**, implement the same interfaces. Each dependency is passed to the agent and can be replaced on its own, without changing the agent.

See [Deploy on AWS](https://opendatasci.readthedocs.io/en/stable/deploy/aws/), and the [FastAPI example](libs/open-data-sci/examples/api/041_fastapi_a2a_aws.py).

---

## Ready-made Python environment

On the desktop, the agent's code runs in a Python environment of its own, created on first launch, so there is nothing to install by hand. The agent adds packages as it needs them: everyday ones at once, any other once you approve the exact version, shown with how many critical and high vulnerabilities are known in it.

| | Libraries |
|--|--|
| Preinstalled | Polars, Pandas, DuckDB, NumPy, SciPy, scikit-learn, statsmodels, matplotlib, seaborn, plotly, Excel/Parquet/Feather readers, lxml |
| Installed when needed | LightGBM, XGBoost, CatBoost, Optuna, SHAP, MLflow, Prophet, imbalanced-learn, UMAP, NetworkX, spaCy, NLTK, GeoPandas, Altair, Streamlit, and more |
| Installed once you approve | Any other PyPI package with prebuilt wheels, e.g., Falcata, FLAML, statsforecast, PyOD, category-encoders, InterpretML, and database/cloud clients |
| Deep learning *(optional)* | PyTorch, JAX, Flax, Optax, Transformers, Sentence-Transformers |

---

## Documentation

The full documentation is available at [opendatasci.readthedocs.io](https://opendatasci.readthedocs.io/en/stable/), with guides to the whole Python SDK, from a first analysis to a multi-tenant service on AWS.

---

## Setup

Full installation and configuration instructions are in the [library README](libs/open-data-sci/README.md), including provider setup, environment variables, TUI flags, slash commands, key bindings, and the Python SDK reference.

---

## Examples

The [examples directory](libs/open-data-sci/examples/README.md) covers five usage patterns:

- **TUI walkthroughs**: interactive sessions with slash commands, file attachments, and keyboard shortcuts
- **Batch scripts**: run the agent autonomously with no human in the loop
- **Jupyter notebooks**: end-to-end ML workflows with the agent kept alive across cells
- **A2A service**: a FastAPI app serving the agent over HTTP, locally or stateless on AWS
- **YAML config files**: an annotated configuration for every supported provider, ready to drop in

---

## For Data Scientists

OpenDataSci takes on the repetitive part of the job: first-pass exploration, baselines, feature engineering cycles and parallel experiments. You keep the part that needs your judgment.

- **Start with a first pass.** Let it explore the data and build a baseline while you think about strategy.
- **Add what you know.** Put your domain knowledge and your team's methods in skills, for the agent to use when they are relevant.
- **Take over whenever you want.** The work is in ordinary notebooks and files in your workspace, so you can carry on without it.

---

<div align="center">
  <sub>Licensed under MIT · Copyright 2027 Farouk Boukil</sub>
</div>
