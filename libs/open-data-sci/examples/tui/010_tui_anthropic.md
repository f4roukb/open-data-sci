# 010 — Exploring data from the TUI

The OpenDataSci TUI is a full-screen terminal UI. It is the fastest way to go from a raw
data file to an analysis — no code required, no notebook to spin up.

## Setup

Set your API key in the environment:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Launching

Pass a file, or a directory to load every data file inside it at once:

```bash
opendatasci sales.csv
opendatasci ./data/                        # all CSV, Excel, Parquet, … files in the folder
opendatasci sales.csv --config examples/configs/config_openai.yaml  # use GPT instead of Claude
```

The TUI opens with a scrollable conversation panel above and an input bar at the bottom.
Type a question and press **Enter**.

---

## A realistic session

Below is a multi-turn exchange. Everything after `>` is what you type; the rest is
what OpenDataSci returns (abbreviated).

---

### Turn 1 — understand the data

```
> What does this dataset contain? Give me the column types, row count, and flag
  anything that looks off — nulls, suspicious values, heavy skew.
```

OpenDataSci loads the file, profiles the schema, computes descriptive statistics for every
column, checks for nulls and outliers, and returns a structured summary. You don't need
to specify the format; it infers it from the file extension.

---

### Turn 2 — dig into a trend

```
> Which product categories grew fastest quarter-over-quarter?
  Show a breakdown with % change and highlight any outliers.
```

OpenDataSci writes Python to compute QoQ growth, executes it in an isolated sandbox, and
reports back the numbers. For step-by-step analysis and charts it works in a notebook,
saved in `opendatasci/notebooks/` in your workspace: open it in Jupyter to see the
code, outputs and charts.

---

### Turn 3 — drill down on something surprising

```
> The Electronics Q3 number looks odd. Is it driven by a few large orders or
  a broad volume increase?
```

The full conversation stays in context, so OpenDataSci remembers the previous analysis.
No need to re-describe the data or the earlier findings.

---

### Turn 4 — get a deliverable

```
> Write a 5-bullet executive summary of the main findings for a Monday morning standup.
```

---

## Slash commands

Type `/` and press **Tab** to autocomplete. All commands take effect immediately.

| Command | What it does |
|---------|--------------|
| `/cancel-all-messages` | Cancels all messages queued while the agent was busy |
| `/cancel-message` | Cancels the most recently queued message |
| `/compact` | Summarises the conversation and replaces it with a compressed version — use this when sessions get long instead of losing context; text after it says what to remember (`/compact keep the model scores`) |
| `/clear` | Clears conversation history |
| `/ls-workspace` | Lists every file in the current workspace |
| `/models` | Picks the primary and secondary provider and model |
| `/config` (alias `/settings`) | Opens the configuration panel (display, models, personalization, and more) |
| `/help` | Prints all available commands with descriptions |
| `/when-done` | Sends the text after it only once the agent has given its final answer (`/when-done now write the report`) |
| `/exit` | Quit |

Sending a message while the agent is busy doesn't get rejected — it's pinned above the input box and runs automatically once the agent is free (unless it's waiting on your answer to a question). Use `/cancel-message` or `/cancel-all-messages` to drop queued messages instead. A `/when-done` message waits longer: until the agent has given its final answer, after everything else queued.

File and folder paths in the agent's messages are links: click one to show it in your file manager.

**When to use `/compact` vs `/clear`:** Use `/compact` to free up context while
keeping the thread going — OpenDataSci summarises what happened and continues. Use `/clear`
when you want a completely clean start on a different question.

---

## Attaching files inline

Prefix any path with `@` to point the agent to it: the agent reads the file itself. Tab-completion works
after `@`, so you can browse your filesystem without typing full paths.

```
> @src/etl_pipeline.py What does this script do and are there any obvious bugs?
```

Works for `.py`, `.sql`, `.md`, `.ipynb`, and plain text files.

---

## Switching providers

Pass a `--config` file to pick a different provider — the TUI's setup wizard
prompts for anything the file doesn't set. See [`examples/configs/`](../configs/)
for an annotated file per provider.

```bash
# Anthropic Claude (default)
opendatasci sales.csv

# OpenAI GPT
opendatasci sales.csv --config examples/configs/config_openai.yaml

# Google Gemini
opendatasci sales.csv --config examples/configs/config_gemini.yaml

# Local model via Ollama  (no API key needed)
opendatasci sales.csv --config examples/configs/config_ollama.yaml

# Self-hosted OpenAI-compatible server (e.g. vLLM)
opendatasci sales.csv --config examples/configs/config_openai_compatible_server.yaml
```

AWS Bedrock, Azure OpenAI, and Google Vertex AI are also supported — see
[`config_bedrock.yaml`](../configs/config_bedrock.yaml),
[`config_azure.yaml`](../configs/config_azure.yaml), and
[`config_vertexai.yaml`](../configs/config_vertexai.yaml) for their auth setup.

---

## Keyboard shortcuts

| Key | Action |
|-----|--------|
| `Enter` | Submit question |
| `Ctrl+L` | Clear conversation |
| `Ctrl+C` | Stop the running turn; press twice while idle to quit |
| `Ctrl+Q` | Quit |
| `Tab` | Cycle `@file` and `/command` completions |
| `Esc` | Focus input / cancel a pending choice or completion popup |

---

## Tips

**Long analyses:** OpenDataSci runs to completion even if the terminal is idle.
Come back and type a follow-up when you're ready.

**Concurrent workers:** For tasks that benefit from concurrency, OpenDataSci may spawn worker agents
automatically. You'll see their output stream in as each one finishes.

**Project-level skills:** Add a skill folder holding a `SKILL.md` to `.opendatasci/skills/`
in your project directory (`.opendatasci/skills/<skill-name>/SKILL.md`) to give
OpenDataSci domain-specific methodology for that project only (e.g. your company's KPI
definitions or preferred modelling approach). You can also ask the agent to write one.
See [Skills](../../docs/guides/skills.md) for the format.
