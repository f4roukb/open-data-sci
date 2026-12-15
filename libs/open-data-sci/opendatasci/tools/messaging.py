"""Agent messaging tools: list_agents and message_agent.

Only offered when agents can reach each other — OpenDataSci running on the desktop,
where several sessions may work in the same workspace at once.
"""

import json
from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from opendatasci.communication.base import BaseCrossSessionCommunicationManager
from opendatasci.tools.base import OpenDataSciBaseTool


class ListAgentsTool(OpenDataSciBaseTool):
    """List the other agents working in this workspace."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "list_agents"
    name: str = TOOL_NAME
    description: str = """\
List the other agents currently working in this workspace, as JSON.

Returns ``{"your_agent_id": ..., "agents": [{"agent_id", "agent_type",
"started_at"}, ...]}``. ``agent_type`` is "agent" for a session's main agent —
started by the user or by someone else — and "worker" for a worker one of them
started. All of them may read and change the same files as you. Call it before
messaging an agent, or when a file keeps changing under you (edit_file refuses
because the file changed since you read it) to find out who else is working here.

Args:
    summary:       3-4 word status label (e.g. "Listing other agents").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me check whether another session is editing this file.").\
"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseCrossSessionCommunicationManager

    @override
    async def _arun(self, summary: str, communication: str | None = None, **kwargs: Any) -> str:
        agents = [a.model_dump(mode="json") for a in await self.manager.list_agents()]
        return json.dumps({"your_agent_id": self.manager.agent_id, "agents": agents}, indent=2)


class MessageAgentTool(OpenDataSciBaseTool):
    """Send a message to another agent in this workspace, or to all of them."""

    class CallArgs(BaseModel):
        message: str
        summary: str
        communication: str | None = None
        agent_id: str | None = None

    TOOL_NAME: ClassVar[str] = "message_agent"
    name: str = TOOL_NAME
    description: str = """\
Send a message to another agent working in this workspace, or to all of them.

The message reaches the other agent as a message from you, with your agent
ID, so it can reply with message_agent. Use it to coordinate work on shared
files: say which file you need and ask the agent editing it to message you
when it is done, rather than retrying edits that keep failing. Keep messages
short and self-contained.

Args:
    message:       The message text.
    agent_id:      ID of the recipient (from list_agents). Omit to broadcast
                   to every other agent in the workspace.
    summary:       3-4 word status label (e.g. "Messaging other agent").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me ask the other session to tell me when it's done.").\
"""
    args_schema: type[BaseModel] = CallArgs

    manager: BaseCrossSessionCommunicationManager

    @override
    async def _arun(
        self,
        message: str,
        summary: str,
        communication: str | None = None,
        agent_id: str | None = None,
        **kwargs: Any,
    ) -> str:
        try:
            delivered = await self.manager.send(message, agent_id=agent_id)
        except ValueError:
            return "You cannot message yourself."
        except LookupError:
            return f"No running agent with ID '{agent_id}'. Call list_agents to see who is running."
        if not delivered:
            return "No other agents are running in this workspace; nothing was sent."
        return f"Message sent to {', '.join(delivered)}."


def create_messaging_tools(manager: BaseCrossSessionCommunicationManager) -> list[BaseTool]:
    """Return the ``list_agents`` and ``message_agent`` tools bound to *manager*."""
    return [ListAgentsTool(manager=manager), MessageAgentTool(manager=manager)]
