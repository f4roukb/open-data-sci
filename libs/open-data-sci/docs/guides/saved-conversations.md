# Saved conversations

A desktop agent saves its conversation whenever a turn ends, pauses for you, fails or is stopped. You can carry it on later, even from another process.

!!! note "They last until the machine restarts"
    Conversations are kept in the system's temporary folder. To keep them longer, [save them somewhere else](#save-them-somewhere-else).

## Carry one on

A conversation belongs to a **session**. Give the agent the same `session_id`, and it continues where it stopped:

```python
from opendatasci import create_desktop_agent

async with create_desktop_agent("sales.csv", session_id="q3-review") as agent:
    ...
```

Without a `session_id`, each agent starts a new conversation. An ID may hold letters, digits, `_` and `-`.

## Find the last one

```python
from opendatasci import Agent, DesktopWorkspace, create_desktop_agent
from opendatasci.agents.desktop_sessions import list_desktop_conversations


async def open_latest(path: str) -> Agent:
    """An agent that carries on the last conversation, or starts one."""
    directory = DesktopWorkspace(path).local_directory
    conversations = await list_desktop_conversations(directory)
    session_id = conversations[0].session_id if conversations else None
    return create_desktop_agent(path, session_id=session_id)
```

The list is newest first. Show `first_message` and `updated_at` to let the user choose.

Pass the workspace's `local_directory`, as here. A relative path finds nothing.

## Show it again

```python
from opendatasci import Agent


async def show_conversation(agent: Agent) -> None:
    transcript = await agent.get_transcript()
    if transcript.compacted:
        print("(earlier turns were summarised)")
    for turn in transcript.turns:
        print(f"> {turn.user_message}\n{turn.agent_response}\n")
    if transcript.pending is not None:
        print("Waiting for your answer.")
```

If something is pending, [answer it](questions-and-approvals.md) before you start a turn.

## Save them somewhere else

An [`Agent` you build yourself](create-an-agent.md#choose-every-part-yourself) saves its conversation in the `checkpointer` you give it. Any LangGraph checkpointer that can delete a thread works, for example [DynamoDB](../api/cloud.md#checkpoints-dynamodbsaver).

- **Who can read it.** A conversation is found by its `tenant_id` and `session_id` together, so an agent of one tenant never gets another's, even with the same session ID.
- **Several processes.** With a checkpointer they share, one process can ask a question and another take the answer.
- **When it saves.** `durability="async"`, the default, saves after every step. `"exit"` saves when the turn ends, pauses, fails or is stopped. That writes less, but if the process dies, its turn is lost. `create_desktop_agent` uses `"exit"`.

A checkpointer that opens a connection, such as `AsyncSqliteSaver.from_conn_string(...)`, can be passed as is: the agent opens and closes it.

`open_desktop_checkpointer` is the one `create_desktop_agent` uses.

## Reference

::: opendatasci.agents.desktop_sessions.list_desktop_conversations

::: opendatasci.agents.desktop_sessions.DesktopConversation

::: opendatasci.agents.desktop_sessions.open_desktop_checkpointer

::: opendatasci.agents.Transcript

::: opendatasci.agents.ConversationTurn
