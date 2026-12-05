# Skills

Skills use the open [Agent Skills](https://agentskills.io/specification) format, so a skill written for any compatible agent plugs in unchanged. A **skill** is a folder holding a `SKILL.md` — YAML frontmatter with a `name` and a `description` of what it does and when to use it, followed by Markdown instructions — plus any files bundled with it that the instructions point to:

```
kaggle-com/
├── SKILL.md            # name + description, then the instructions
└── references/
    ├── competitions.md
    └── datasets.md
```

The agent sees every skill's name and description (`list_skills`), loads a skill's instructions into its system prompt when relevant (`load_skill(skill_name=...)`), and loads a bundled file when the instructions point to it (`load_skill(file="references/competitions.md")`). One skill and one of its files are active at a time.

The agent resolves skills at runtime via a `BaseSkillStore`. The default implementation, `LocalSkillStore`, loads skill folders from local directories.

## Built-in skills

The library ships with built-in skills covering data science, machine learning, deep learning, competitive data science, quantitative analysis, data science education, and curated entry points into specific external sites (`kaggle-com`, `arxiv-org`, `huggingface-co`, `github-com`, `paperswithcode-com`, `finance-yahoo-com`). They are loaded automatically; no configuration is needed.

## Custom skills

`create_agent()` scans skills in three layers, in increasing order of precedence: the
bundled built-ins, then the current workspace's own `.opendatasci/skills/` directory, then an
explicit `OpenDataSciConfig.skills_directory` (or the `SKILLS_DIRECTORY` env var) override if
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
from opendatasci import create_agent, OpenDataSciConfig

config = OpenDataSciConfig(skills_directory="my_skills/")

async with create_agent("data.csv", config=config) as agent:
    ...
```

Only text files bundled with a skill can be loaded, and only from inside the skill's folder.
Scripts bundled with a skill are not executed for you: the agent can read them, but runs code
in its own sandbox.

## Custom skill store

Subclass `BaseSkillStore` to load skills from any source (a database, remote store, etc.) and pass the instance to `Agent`. `parse_skill_md()` splits a `SKILL.md` into its frontmatter and body:

```python
from opendatasci.skills.base import BaseSkillStore, Skill, SkillFile, parse_skill_md
from opendatasci.agents.agents import Agent
from opendatasci import LocalWorkspace, OpenDataSciConfig

class RemoteSkillStore(BaseSkillStore):
    async def list_skills(self) -> dict[str, Skill]: ...
    async def load(self, name: str) -> Skill | None: ...
    async def load_file(self, skill: str, path: str) -> SkillFile | None: ...

async with Agent(
    workspace=LocalWorkspace("data.csv"),
    skill_store=RemoteSkillStore(),
    config=OpenDataSciConfig(),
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

::: opendatasci.skills.base.parse_skill_md
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.skills.base.BaseSkillStore
    options:
      show_root_heading: true
      show_source: false

---

::: opendatasci.skills.local.LocalSkillStore
    options:
      show_root_heading: true
      show_source: false
