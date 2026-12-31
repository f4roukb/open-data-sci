# Questions and approvals

The agent can pause a turn to ask you something:

| The stream ends with | It wants | Answer with |
|---|---|---|
| `input_required` | A choice, or your own words | `agent.resume_with_input("...")` |
| `approval_required` | A yes or a no before it acts: running a command, installing a package, reaching a new site, ... | `agent.resume_with_approval(True)` |

Both methods return the rest of the turn as a new stream, which can end with another question. The [quickstart](../get-started/quickstart.md#3-answer-the-agent) has a loop that handles this in a terminal.

!!! warning "Approvals are not a safety barrier"
    For commands and notebook cells, the model decides when to ask, and nothing checks its decision. What holds in every case is the sandbox: see [Sandbox limits](sandbox-limits.md).

## Show an approval

Show all three fields of the event: `description` says in plain language what the action does, `command` is the action itself, and `heads_up` warns of what could go wrong, when there is something.

If the user refuses, the agent is told so and carries on without it.

## Answer later

A paused turn waits as long as needed, and the question is saved with the [conversation](saved-conversations.md). You can answer from another request, or after a restart, with an agent of the same session. Until then, `astream` raises `RuntimeError`.

To find out what a conversation waits for, without the event:

```python
from opendatasci import Agent


async def waiting_for(agent: Agent) -> str | None:
    pending = (await agent.get_transcript()).pending
    if pending is None:
        return None
    if pending.type == "approval_required":
        return pending.command
    return pending.content
```

To drop the question instead of answering it, [undo the turn](run-turns.md#undo-a-turn).

## Run unattended

In a batch job, nobody can answer. Refuse approvals, and let the agent use its judgment on questions:

```python
from opendatasci import Agent, Invocation


async def run_unattended(agent: Agent, text: str) -> str:
    """Run one turn with nobody to answer, and return the agent's response."""
    events = agent.astream(Invocation.from_text(text))
    while True:
        async for event in events:
            if event.type == "response":
                return event.content
            if event.type == "error":
                raise RuntimeError(event.content)
        if await agent.is_approval_required():
            events = agent.resume_with_approval(False)
        else:
            events = agent.resume_with_input("Use your best judgment.")
```

Approve instead only where losing the machine and everything it can reach would be acceptable, such as a throwaway container.

## Ask from your own tools

A tool pauses the agent with `ask_user`, and gets the answer back. The user sees the same events as for a built-in tool:

```python
from langchain_core.tools import tool

from opendatasci.agents import ApprovalRequest, InputRequest, ask_user


@tool
def publish_report(title: str) -> str:
    """Publish the report to the team's wiki."""
    space = ask_user(
        InputRequest(question="Which space?", choices=["Sales", "Finance"])
    )
    approved = ask_user(
        ApprovalRequest(
            command=f"Publish {title!r} in {space}",
            description="Publishes the report. The whole team will see it.",
        )
    )
    if not approved:
        return "The user declined."
    # Publish it here, after the questions.
    return f"Published in {space}."
```

**Ask before you act.** After each answer the tool runs again from its start, with the answers so far. Anything it did before a question is done again.

Pass your tools to [`Agent(tools=[...])`](create-an-agent.md#choose-every-part-yourself).

## Explain a command before you ask

When your tool runs a command the model wrote, your user may not understand it. `HumanApprovalManager` has a model explain it, and asks for the approval:

```python
import asyncio
import shlex

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool, tool

from opendatasci.human_inputs import HumanApprovalManager


def create_dvc(llm: BaseChatModel) -> BaseTool:
    approvals = HumanApprovalManager(llm)

    @tool
    async def dvc(arguments: str) -> str:
        """Run a DVC command in the project, such as "push"."""
        if not await approvals.ask_for_command_approval(f"dvc {arguments}"):
            return "The user declined."
        process = await asyncio.create_subprocess_exec(
            "dvc", *shlex.split(arguments), stdout=asyncio.subprocess.PIPE
        )
        output, _ = await process.communicate()
        return output.decode()

    return dvc
```

A small, cheap model is enough. To ask for approval in another way in your tools, such as from an administrator, subclass `BaseHumanApprovalManager`.

## Reference

::: opendatasci.agents.ask_user

::: opendatasci.agents.ApprovalRequest

::: opendatasci.agents.InputRequest

::: opendatasci.agents.pending_request

::: opendatasci.human_inputs.HumanApprovalManager
    options:
      members: false

::: opendatasci.human_inputs.BaseHumanApprovalManager

::: opendatasci.human_inputs.CommandImpactAssessment
    options:
      members: false
