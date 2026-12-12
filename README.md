<div align="center">
  <img src="resources/logo/logo-light.png" alt="OpenDataSci" width="70%" />
</div>

<div align="center">

[![CI](https://github.com/f4roukb/open-data-sci/actions/workflows/continuous-integration.yaml/badge.svg)](https://github.com/f4roukb/open-data-sci/actions/workflows/continuous-integration.yaml)
[![PyPI version](https://img.shields.io/pypi/v/open-data-sci.svg)](https://pypi.org/project/open-data-sci/)
[![Python versions](https://img.shields.io/pypi/pyversions/open-data-sci.svg)](https://pypi.org/project/open-data-sci/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![GitHub release](https://img.shields.io/github/v/release/f4roukb/open-data-sci.svg)](https://github.com/f4roukb/open-data-sci/releases)

</div>

OpenDataSci is a secure AI agent specialized in data science and machine learning. It works autonomously: plans, codes, corrects itself, iterates, and accumulates knowledge about your data across sessions. A from-scratch run scored **top-30% among 3,000+ teams** in a live Kaggle competition, with **zero guidance**. OpenDataSci runs anywhere: It runs on your **Linux/macOS desktop**, offering a Claude-Code-adjacent experience, it runs in the **AWS cloud** as a stateless, multi-tenant service, its swappable backends leave room for other cloud providers, technologies and stacks, and it is compatible with **self-hosted deployments** (any OpenAI-compatible server). 

<div align="center">
  <img src="resources/demo/run-open-data-sci-fast.gif" alt="OpenDataSci demo" width="95%" />
</div>

---

## Contents

- [Benchmark](#benchmark)
- [What does OpenDataSci do?](#what-it-does)
- [Supported LLM providers](#supported-llm-providers)
- [Desktop and AWS cloud](#desktop-and-aws-cloud)
- [Architecture](#architecture)
- [Built-in ML library surface](#built-in-ml-library-surface)
- [Documentation](#documentation)
- [Setup](#setup)
- [Examples](#examples)
- [For Data Scientists](#for-data-scientists)

---

## Benchmark

**OpenDataSci v0.1.0 scored AUC 0.95069 -- Top-30% finish among 3k+ teams and 36k+ submissions.** ([Kaggle Playground Series S6E5](https://www.kaggle.com/competitions/playground-series-s6e5/leaderboard?tab=public&search=farouk+boukil))

The task was to predict whether an F1 driver will pit on the next lap. Pit stops are rare, making class imbalance a core challenge. The right call depends on dozens of interacting variables that require careful feature engineering and proper temporal handling.

The winner scored AUC 0.95503 across 195 submissions. That marginal gap relative to OpenDataSci's one-shot resolution cost a month of full-time work: a dozen model families, deep learning, notebooks with up to 400 hand-engineered features, AutoML sweeps across 4 libraries, AutoFE tools that either failed or timed out, and 186 out-of-fold models to ensemble. Claude was used throughout, yet repeatedly had to be talked out of giving up early and kept regenerating entire notebooks for marginal impact.

OpenDataSci needed one instruction: try to win the competition. Given only the zipped data, with no domain hints, prompt tuning, or human guidance, it explored the data, engineered features, tuned models, built diverse ensembles, and created a submission.

Find the winner's full writeup [here](https://www.kaggle.com/competitions/playground-series-s6e5/writeups/1st-place-by-the-skin-of-my-teeth).

---

## What does OpenDataSci do?

Most "AI for data" tools turn you into the bottleneck. Every experiment starts with re-explaining your data from scratch. Every output still needs a data scientist to verify. Every wrong turn costs a full cycle: prompt, wait, review, correct, repeat. And the moment you close the session, every insight and learned quirk of your dataset is gone.

**OpenDataSci is the expert you need.** It plans rigorously, executes, and catches its own mistakes before they reach you. When it goes in the wrong direction, it self-corrects. Every insight it uncovers is persisted and carried forward across sessions, so the next experiment starts smarter than the last. You set the goal. It does the work.

| | |
|--|--|
| **Near-zero config** | Point it at your data and go — a setup wizard walks you through provider/model choice on first run |
| **Full workflow** | EDA, cleaning, feature engineering, modelling, evaluation, visualisation, reporting |
| **Self-correcting** | Reviews and revises its own steps, and recovers from wrong turns without starting over |
| **Sandboxed execution** | Runs shell commands, Python included, safely inside your workspace |
| **Parallel agents** | Up to 3 concurrent subagents running parallel code executions — in the background, non-blocking |
| **Per-project knowledge accumulation** | Data schema, profiles, and notes carry over across sessions |
| **Skills** | Built-in skills (e.g., Data Science, Machine Learning) plus your own in the open [Agent Skills](https://agentskills.io/specification) format, in `.opendatasci/skills/`. The agent can write them too |
| **Web search** | Look up papers, docs, and library changelogs mid-analysis |
| **MCP** | Connect internal tools, databases, and proprietary APIs |
| **A2A** | Serve the agent to other agents over the A2A protocol, from a web app you own |
| **Built-in TUI** | Use within your development environment (e.g., VSCode, Cursor) or from any terminal. It shows what the agent is doing as one running commentary |
| **Human-in-the-loop** | Pauses at genuine decision forks, then gets on with it |

---

## Supported LLM providers

OpenDataSci supports every major cloud provider and fully self-hosted deployments. Use your existing infrastructure, stay within your compliance boundary, or keep costs low with a local model.

- Anthropic
- OpenAI
- AWS Bedrock
- Google Gemini (AI Studio)
- Google Vertex AI
- Azure OpenAI
- Ollama (local)
- OpenAI-compatible servers (e.g., vLLM server)

You can take it a step further and mix providers within a single session: one model for heavy reasoning, another for lightweight tasks like summarisation.

---

## Desktop and AWS cloud

OpenDataSci runs both on your desktop and in the AWS cloud. Every stateful dependency the agent relies on is built behind a swappable interface: the desktop implementations are the defaults, and AWS ones (S3, DynamoDB, Bedrock AgentCore) turn the agent into a stateless, multi-tenant service. Support for other cloud providers, technologies and stacks can be added by implementing the same interfaces, without touching the agent itself. See [Desktop and AWS Cloud](libs/open-data-sci/README.md#desktop-and-aws-cloud) in the library README, and the [table of dependencies and their implementations](https://opendatasci.readthedocs.io/en/latest/api/#desktop-and-aws-cloud).

---

## Architecture

<div align="center">
  <img src="design/architecture.png" alt="OpenDataSci architecture" width="100%" />
</div>

The agent is one LangGraph state machine (plan, execute, self-review) that is handed every dependency it relies on. The desktop and AWS columns show what each dependency is backed by in each mode. The TUI, the Python SDK and the A2A routes are the three ways in.

---

## Built-in ML library surface

No setup friction. On the desktop, the agent's code runs in a managed Python environment, created on first launch, that the agent can extend from an allowlist of trusted packages.

| | Libraries |
|--|--|
| Preinstalled | Polars, Pandas, DuckDB, NumPy, SciPy, scikit-learn, statsmodels, matplotlib, seaborn, plotly, Excel/Parquet/Feather readers, lxml |
| Installed by the agent when needed | LightGBM, XGBoost, CatBoost, Optuna, SHAP, MLflow, Prophet, PyOD, imbalanced-learn, UMAP, NetworkX, category-encoders, InterpretML, and database/cloud clients |
| Deep learning *(optional)* | PyTorch, JAX, Flax, Optax, Transformers, Sentence-Transformers |

--------|-----------|
| DataFrames | Polars, Pandas |
| Database connectivity | DuckDB |
| File formats | Excel/Parquet/Feather (via Pandas), XML (lxml) |
| Numerics | NumPy, SciPy |
| Classical ML | scikit-learn, LightGBM, CatBoost, XGBoost, statsmodels |
| Deep learning *(optional)* | PyTorch, JAX, Flax, Optax, Transformers, Sentence-Transformers |
| AutoML / tuning | Optuna |
| Forecasting | Prophet |
| Interpretability | SHAP |
| Anomaly detection | PyOD |
| Imbalanced data | imbalanced-learn |
| Dimensionality reduction | UMAP |
| Graph analysis | NetworkX |
| Feature engineering | category-encoders |
| Visualisation | matplotlib, seaborn, plotly |

---

## Documentation

The full documentation is available at [opendatasci.readthedocs.io](https://opendatasci.readthedocs.io/en/latest/), covering getting started, the Python SDK API reference, and configuration.

---

## Setup

Full installation and configuration instructions are in the [library README](libs/open-data-sci/README.md), including provider setup, environment variables, TUI flags, slash commands, key bindings, and the Python SDK reference.

---

## Examples

The [examples directory](libs/open-data-sci/examples/README.md) covers every supported provider across five usage patterns:

- **TUI walkthroughs**: interactive sessions with slash commands, file attachments, and keyboard shortcuts
- **Batch scripts**: run the agent autonomously with no human in the loop
- **Jupyter notebooks**: end-to-end ML workflows with the agent kept alive across cells
- **A2A service**: a FastAPI app serving the agent over HTTP, locally or stateless on AWS
- **YAML config files**: annotated provider configurations ready to drop in

---

## For Data Scientists

If you already know what you're doing, **OpenDataSci removes the friction that eats your time**: boilerplate EDA, repetitive feature engineering cycles, juggling notebooks across experiments. You stay focused on what actually requires your judgment, like improving business metrics.

Use it as a first-pass analyst: let it explore the data, surface what matters, and run the baseline while you think about strategy. Spin up parallel experiments without managing multiple environments. Inject your domain knowledge via skill files and have it applied consistently across every run. When you want to take the wheel, take it. OpenDataSci hands off cleanly.

The benchmark above was a from-scratch run with no expert guidance. With yours, it will certainly further!

---

<div align="center">
  <sub>Licensed under Apache 2.0 · Copyright 2026 Farouk Boukil</sub>
</div>
