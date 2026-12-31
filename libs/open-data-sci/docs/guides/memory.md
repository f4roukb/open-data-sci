# Memory

The agent remembers two things:

- **Your datasets,** from one conversation to the next: what is in them, and what it learned about them.
- **The conversation,** for as long as it lasts. See [What the model is sent](messages.md) for how, and [Saved conversations](saved-conversations.md) to carry one on.

To teach it a method rather than facts about a dataset, write a [skill](skills.md).

## What it remembers about a dataset

- **A profile:** its shape, column types, missing values and distributions. The agent computes it once.
- **Notes:** what it found out, or what you told it, such as "revenue is in thousands".

It reads both before it works on the dataset, so you don't have to explain it again. To make it remember something, just tell it.

A dataset is recognised by its content. If you rename or move the file, the agent still knows it. If the content changes, it starts anew.

## Read and correct it

On the desktop, this memory is in the workspace, as Markdown files:

```
.opendatasci/knowledge/
├── index.md                  # the list of what is below
└── datasets/<id>/
    ├── profile.md
    └── notes.md
```

You can edit them, and share them with your team through version control. They follow the [Open Knowledge Format](https://github.com/open-knowledge-format/open-knowledge-format), whose fields at the top of a file tell the agent how much to trust it:

| Field | What the agent is told |
|---|---|
| `status: deprecated` | Not to rely on it |
| `stale_after: 2027-06-30` | To check it again after this date |
| `verified`, by a person | That someone reviewed it, until the agent changes it |

## Use it from your code

```python
from pathlib import Path

from opendatasci.context.desktop import DesktopContextStore


async def add_note(workspace: Path, dataset: str, note: str) -> str:
    """Add a note on a dataset, and return all that is known about it."""
    async with DesktopContextStore(workspace).session() as store:
        await store.update_dataset_info(dataset, note)
        return await store.read_dataset_info(dataset)
```

This is a way to give the agent what your data catalogue already knows.

## Keep it somewhere else

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) keeps this memory in its `context_store`: `DesktopContextStore`, [`DynamoDBContextStore`](../deploy/aws.md) on AWS, or your own subclass of `BaseContextStore`. A subclass has five methods to write:

| Method | What it does |
|---|---|
| `session` | Opens and closes the store, as an async context manager |
| `_resolve` | Finds a dataset: its full path, and a hash of its content |
| `_resource` | Names a dataset, for the `resource` field of its files |
| `_read_concept` | Reads the notes or the profile of a hash: its fields and its text, or `None` |
| `_write_concept` | Saves them, and returns where |

## Reference

::: opendatasci.context.BaseContextStore

::: opendatasci.context.desktop.DesktopContextStore
    options:
      members:
        - root
