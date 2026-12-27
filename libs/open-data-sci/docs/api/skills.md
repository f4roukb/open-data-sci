# Skills

Skills use the open [Agent Skills](https://agentskills.io/specification) format, so a skill written for any compatible agent plugs in unchanged. A **skill** is a folder holding a `SKILL.md` — YAML frontmatter with a `name` and a `description` of what it does and when to use it, followed by Markdown instructions — plus any files bundled with it that the instructions point to:

```
kaggle-com/
├── SKILL.md            # name + description, then the instructions
└── references/
    ├── competitions.md
    └── datasets.md
```

The agent sees every skill's name and description (`list_skills`), loads a skill's instructions when relevant (`load_skill(skill_name=...)`), and loads a bundled file when the instructions point to it (`load_skill(file="references/competitions.md")`). One skill and one of its files are active at a time, for the current turn.

A loaded skill or file reaches the model as a `SkillMessage` in the conversation, right after the step that loaded it, not in the system prompt. The conversation only grows, so loading a skill mid-turn leaves the prompt before it, and the provider's cache of it, unchanged. `load_skill` leaves the message in the agent's `ToolOutputQueue`, and the agent's synchronization step delivers it, as it does images ([Computer Use](computer_use.md)). If you build the agent's tools yourself (`Agent(tools=...)`), pass `create_agent_tools(...)` or `create_skill_tools(...)` a `ToolOutputQueue`, and give the agent the same one: `Agent(tools=..., tool_outputs=queue)`. A queue made without an inbox keeps its messages in memory; `ToolOutputQueue(desktop_tool_outputs_inbox(session_temp_dir, agent_id))` keeps them in the session's temp folder, as the agent's own does for a workspace on this machine.

The agent resolves skills at runtime via a `BaseSkillStore`. The default implementation, `DesktopSkillStore`, loads skill folders from directories on the desktop's filesystem.

A skill is available in every OpenDataSci mode unless its frontmatter restricts it, with the space-separated list of modes as an Agent Skills `metadata` entry:

```yaml
---
name: python-environment
description: ...
metadata:
  app-modes: desktop
---
```

A store built with a `mode` offers only the skills available in that mode: `create_desktop_agent()` builds one for `DESKTOP`; a service serving agents to others builds its store for `CLOUD` ([Deploying on AWS](cloud.md)).

## Built-in skills

Three built-in skills are available in every mode: `data-science`, `machine-learning` (AutoML included) and `quantitative-analysis`.

The others are only available on the desktop: `deep-learning`, `data-science-competitions`, `python-environment` (the agent's managed Python environment, MLflow experiment tracking and the installable libraries), and curated entry points into specific external sites (`kaggle-com`, `arxiv-org`, `huggingface-co`, `github-com`, `paperswithcode-co`, `finance-yahoo-com`).

`create_desktop_agent()` loads them automatically; no configuration is needed. To offer a desktop-only skill in the cloud, add a copy without its `app-modes` entry to your own skills.

## Custom skills

`create_desktop_agent()` scans skills in three layers, in increasing order of precedence: the
bundled built-ins, then the current workspace's own `.opendatasci/skills/` directory, then an
explicit `OpenDataSciConfig.skills_directory` (or the `OPENDATASCI_SKILLS_DIRECTORY` env var) override if
set. A name that exists at more than one layer resolves to the highest-precedence one.

The simplest way to add a skill to a single workspace is to drop its folder into the
workspace's `.opendatasci/skills/` directory — no configuration needed.

The agent can write skills too: ask it to turn what it learned into a skill and it writes
`.opendatasci/skills/<name>/SKILL.md` (plus any `references/`) with its file tools, ready for
this and later sessions. The rest of `.opendatasci/` stays off-limits to it, and code it runs
still can't write anywhere in `.opendatasci/`.

To share skills across workspaces, point `skills_directory` at a directory of skill folders:

```
my_skills/
    trading/
        SKILL.md
        references/
            execution.md
            risk.md
    pdf/                # e.g. a skill published for another agent
        SKILL.md
        reference.md
```

```python
from opendatasci import create_desktop_agent, OpenDataSciConfig

config = OpenDataSciConfig(skills_directory="my_skills/")

async with create_desktop_agent("data.csv", config=config) as agent:
    ...
```

Only text files bundled with a skill can be loaded, and only from inside the skill's folder.
Scripts bundled with a skill are not executed for you: the agent can read them, but runs code
in its own sandbox.

## Custom skill store

Subclass `BaseSkillStore` to load skills from any source (a database, remote store, etc.) and pass the instance to `Agent`. Implement the three storage methods below; the public `list_skills`, `load` and `load_file` call them and leave out the skills not available in the store's `mode`.

```python
from opendatasci.skills import BaseSkillStore, Skill, SkillFile
from opendatasci import Agent


class RemoteSkillStore(BaseSkillStore):
    async def _list_skills(self) -> dict[str, Skill]: ...
    async def _load(self, name: str) -> Skill | None: ...
    async def _load_file(self, skill: str, path: str) -> SkillFile | None: ...


async with Agent(
    workspace=workspace,
    skill_store=RemoteSkillStore(),
    # ...and the other dependencies, as in Agent
) as agent:
    ...
```

## Reference

::: opendatasci.skills.base.Skill
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.skills.base.SkillFile
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.skills.base.BaseSkillStore
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.skills.desktop.DesktopSkillStore
    options:
      show_root_heading: true
      show_source: false
