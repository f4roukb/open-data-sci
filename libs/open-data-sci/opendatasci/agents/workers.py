"""WorkerAgent: one-shot worker agent for a single delegated subtask."""

# Deliberately free of any dependency on opendatasci.tools.factory, unlike
# opendatasci.agents.agents, so that opendatasci.tools.tasks can import
# WorkerAgent directly at module level without an import cycle.

import logging
from collections.abc import Collection
from contextlib import nullcontext
from typing import Any, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from opendatasci._utils.message_utils import get_message_text_content, to_text_content_blocks
from opendatasci.agents.graphs import WorkerGraphFactory
from opendatasci.agents.nodes import SynchronizationNode
from opendatasci.agents.states import AgentState
from opendatasci.communication.base import (
    AgentType,
    BaseCrossSessionCommunicationManager,
    new_agent_id,
)
from opendatasci.entities.providers import Provider
from opendatasci.entities.skills import Skill
from opendatasci.entities.subagents import SUBAGENT_TAG
from opendatasci.memory.messages import AgentToAgentMessage, SkillMessage
from opendatasci.models.factory import with_retry
from opendatasci.prompts.caching import cached_system_prompt
from opendatasci.prompts.prompt_templates import WORKER_MESSAGING_PROMPT
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.messaging import create_messaging_tools

logger = logging.getLogger(__name__)

WORKER_MAX_STEPS: int = 50

# Signature: (event_type, content, metadata | None) -> None
OnEventCallback = Callable[[str, str, "dict[str, Any] | None"], None]

_ARGS_PREVIEW_LEN = 80


class WorkerAgent:
    """An agent that does one task and returns the result, without a conversation.

    Args:
        tools: What it can do.
        llm: The model it runs on.
        provider: The provider *llm* is from.
        disabled_tools: Names of tools to leave out.
        cross_session_manager: The messaging of the agent that starts it. The worker
            can then write to the other agents, and they to it.
        agent_id: Its ID for messaging. A new one when omitted.
        tool_outputs: The queue *tools* leave images or skills in, if they do.
    """

    def __init__(
        self,
        tools: list[BaseTool],
        llm: BaseChatModel,
        provider: Provider,
        disabled_tools: Collection[str] = (),
        cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
        agent_id: str | None = None,
        tool_outputs: ToolOutputQueue | None = None,
    ) -> None:
        self.agent_id = agent_id or new_agent_id()
        self._messaging: BaseCrossSessionCommunicationManager | None = None
        self._messaging_prompt = ""
        if cross_session_manager is not None:
            self._messaging = cross_session_manager.for_agent(self.agent_id, AgentType.WORKER)
            tools = [*tools, *create_messaging_tools(self._messaging)]
            self._messaging_prompt = WORKER_MESSAGING_PROMPT.format(
                worker_id=self.agent_id, parent_id=cross_session_manager.agent_id
            )
        self._provider = provider
        tools = [tool for tool in tools if tool.name not in disabled_tools]
        _llm_with_tools = with_retry(llm.bind_tools(tools))
        self._current_system_prompt: str = ""

        self._graph = WorkerGraphFactory(
            llm_with_tools=_llm_with_tools,
            tools=tools,
            build_system_context=self._build_system_context,
            # What its tools left for it, and messages from other agents, reach
            # the worker between tool calls.
            synchronization_node=(
                SynchronizationNode(
                    cross_session_manager=self._messaging, tool_outputs=tool_outputs
                )
                if self._messaging is not None or tool_outputs is not None
                else None
            ),
        ).build()

    def _build_system_context(self, state: AgentState) -> list[SystemMessage]:
        return [
            SystemMessage(
                content=cached_system_prompt(self._current_system_prompt, self._provider)  # type: ignore[arg-type]
            )
        ]

    async def ainvoke(
        self,
        task: str,
        system_prompt: str,
        on_event: OnEventCallback | None = None,
        messages_out: "list[Any] | None" = None,
        initial_active_skills: "list[Skill] | None" = None,
    ) -> str:
        """Do a task, and return the final answer.

        Args:
            task: What to do, with all it needs to know.
            system_prompt: Its instructions.
            on_event: Called as it works, with the kind of event, its text and its
                details: ``task_tool_call`` and ``task_tool_result``.
            messages_out: A list to add all of its messages to.
            initial_active_skills: Skills it starts with.

        Raises:
            RuntimeError: If it ended without an answer.
        """
        async with self._messaging or nullcontext():
            return await self._ainvoke(
                task, system_prompt, on_event, messages_out, initial_active_skills
            )

    async def _ainvoke(
        self,
        task: str,
        system_prompt: str,
        on_event: OnEventCallback | None,
        messages_out: "list[Any] | None",
        initial_active_skills: "list[Skill] | None",
    ) -> str:
        self._current_system_prompt = system_prompt + self._messaging_prompt
        skills = list(initial_active_skills or [])
        initial_state = AgentState(
            messages=[
                AgentToAgentMessage(content=to_text_content_blocks(task)),
                *(SkillMessage.of(skill) for skill in skills),
            ],
            active_skills=skills,
        )
        invoke_config: RunnableConfig = {
            "tags": [SUBAGENT_TAG],
            "recursion_limit": WORKER_MAX_STEPS * 2 + 1,
        }

        final_state: dict[str, Any] | None = None

        if on_event is not None:
            async for event in self._graph.astream_events(
                initial_state, version="v2", config=invoke_config
            ):
                kind = event["event"]
                if kind == "on_tool_start":
                    tool_name = event["name"]
                    args = event["data"].get("input") or {}
                    args_preview = str(args)[:_ARGS_PREVIEW_LEN]
                    summary = args.get("summary", "") if isinstance(args, dict) else ""
                    on_event(
                        "task_tool_call",
                        tool_name,
                        {"args_preview": args_preview, "summary": summary},
                    )
                elif kind == "on_tool_end":
                    tool_name = event["name"]
                    output = event["data"].get("output")
                    if isinstance(output, ToolMessage):
                        content = output.content
                    elif isinstance(output, str):
                        content = output
                    else:
                        content = ""
                    is_error = isinstance(output, ToolMessage) and output.status == "error"
                    on_event(
                        "task_tool_result", tool_name, {"success": not is_error, "output": content}
                    )
                elif kind == "on_chain_end" and event.get("name") == "LangGraph":
                    final_state = event["data"].get("output")
        else:
            final_state = await self._graph.ainvoke(initial_state, config=invoke_config)

        if messages_out is not None and final_state is not None:
            final_messages = final_state.get("messages", [])
            dummy_state = AgentState(
                messages=[],
                active_skills=final_state.get("active_skills", []),
                active_skill_files=final_state.get("active_skill_files", []),
            )
            sys_messages = self._build_system_context(dummy_state)
            messages_out.extend([*sys_messages, *final_messages])

        if final_state is None:
            raise RuntimeError("Worker graph ended without producing output")

        messages = final_state.get("messages", [])
        if not messages:
            raise RuntimeError("Worker graph ended with no messages")

        last = messages[-1]
        return get_message_text_content(last).strip()
