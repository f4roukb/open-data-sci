# Skills

A **skill** teaches the agent how to do something: your team's way of measuring churn, a forecasting method, the traps of an internal dataset. The agent sees what each skill is for, and loads one when the work calls for it.

Skills use the open [Agent Skills](https://agentskills.io/specification) format, so you can share them with other agents that support it.

## Write a skill

A skill is a folder with a `SKILL.md`. For one workspace, put it in `.opendatasci/skills/`:

```
my-project/
└── .opendatasci/
    └── skills/
        └── churn/
            ├── SKILL.md
            └── references/
                └── segments.md
```

```markdown
---
name: churn
description: How we define and measure churn. Use for any churn analysis.
---
# Churn

A customer has churned after 90 days without an order. Exclude trial accounts.

To compare customer segments, read `references/segments.md`.
```

- **`name`** is the folder's name.
- **`description`** is what the agent decides on. Say what the skill does and when to use it.
- **Other files** are loaded only when the instructions lead the agent to them. Keep `SKILL.md` short, and put details there. Only text files can be loaded.

That's all: the agent has it from its next turn.

You can also ask the agent to write a skill from what it just learned. It saves it in the same place, for later conversations too.

## Share skills between workspaces

Keep them in a folder of their own, and point the agent to it:

```python
from opendatasci import OpenDataSciConfig, create_desktop_agent

config = OpenDataSciConfig(skills_directory="/home/me/my-skills")

async with create_desktop_agent("sales.csv", config=config) as agent:
    ...
```

When two skills have the same name, `skills_directory` wins over the workspace, which wins over the built-in skills. This lets you replace a built-in one.

## Built-in skills

| Skill | What it covers |
|---|---|
| `data-science` | Turning a question into a sound analysis |
| `machine-learning` | Building and evaluating predictive models |
| `quantitative-analysis` | Time series, risk, optimisation and other quantitative work |
| `deep-learning` | Neural networks, with JAX or PyTorch. Needs the [deep learning libraries](python-environment.md#deep-learning) |
| `data-science-competitions` | Working through a competition, phase by phase |
| `python-environment` | Which packages the agent can use and install |
| `arxiv-org`, `finance-yahoo-com`, `github-com`, `huggingface-co`, `kaggle-com`, `paperswithcode-co` | Getting the most from each site |

The first three are for every agent, and the others for desktop agents only.

## Limit a skill to the desktop or the cloud

A skill is for every agent, unless its metadata says otherwise. This one is for desktop agents only:

```yaml
---
name: local-reports
description: How to publish a report from this machine.
metadata:
  app-modes: desktop
---
```

`app-modes` is `desktop`, `cloud`, or both separated by a space. To offer a built-in desktop skill in the cloud, add a copy without this entry to your own skills.

## Keep skills somewhere else

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) gets its skills from a `skill_store`. Use `DesktopSkillStore` for folders on this machine, [`S3SkillStore`](../deploy/aws.md) on AWS, or write your own:

```python
from opendatasci.skills import BaseSkillStore, Skill, SkillFile


class MemorySkillStore(BaseSkillStore):
    """Skills kept in a dictionary: name to the text of ``SKILL.md``."""

    def __init__(self, skills: dict[str, str]) -> None:
        super().__init__()
        self._skills = skills

    async def _list_skills(self) -> dict[str, Skill]:
        return {
            name: Skill.parse(name, text)
            for name, text in self._skills.items()
        }

    async def _load(self, name: str) -> Skill | None:
        text = self._skills.get(name)
        return Skill.parse(name, text) if text is not None else None

    async def _load_file(self, skill: str, path: str) -> SkillFile | None:
        return None  # these skills have no other files
```

Pass a `mode` to `super().__init__` to leave out the skills made for the other one.

## Reference

::: opendatasci.skills.BaseSkillStore

::: opendatasci.skills.desktop.DesktopSkillStore
    options:
      members: false

::: opendatasci.skills.Skill

::: opendatasci.skills.SkillFile
