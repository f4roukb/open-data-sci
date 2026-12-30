from typing import Any, Callable

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

from opendatasci._utils.message_utils import is_final_ai_message
from opendatasci.agents.chat_history import ChatHistoryBuilder
from opendatasci.agents.nodes import AgentNode, BaseNode, BuildSystemContext
from opendatasci.agents.states import AgentState
from opendatasci.models.factory import RetryRunnable

AgentCompiledGraph = CompiledStateGraph[AgentState, Any, AgentState, AgentState]


def _route_after_llm_call(state: AgentState) -> str | list[Send]:
    """Each tool call runs as a task of its own, so that when one pauses to ask
    the user, the answer reaches that call and the others don't run again."""
    # ``messages`` can be empty when a maintenance ``update_state`` (compact,
    # rewind) wipes the turn; there is no pending work in that case.
    if not state.messages:
        return END
    last = state.messages[-1]
    if is_final_ai_message(last):
        return END
    assert isinstance(last, AIMessage)
    return [Send("tools", [call]) for call in last.tool_calls]


def _compile_graph(
    agent_node: AgentNode,
    tools: list[BaseTool],
    synchronization_node: BaseNode | None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> AgentCompiledGraph:
    """The agent ⇄ tools loop, with *synchronization_node* (if any) after each tool step."""
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node.to_async_callable())
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", _route_after_llm_call, ["tools", END])
    if synchronization_node is not None:
        graph.add_node("sync_task_updates", synchronization_node.to_async_callable())
        graph.add_edge("tools", "sync_task_updates")
        graph.add_edge("sync_task_updates", "agent")
    else:
        graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


class AgentGraphFactory:
    """Builds the execution graph for the main agent."""

    def __init__(
        self,
        *,
        get_llm_with_tools: Callable[[AgentState], RetryRunnable],
        tools: list[BaseTool],
        synchronization_node: BaseNode | None,
        build_system_context: BuildSystemContext,
        chat_history_builder: ChatHistoryBuilder | None,
        checkpointer: BaseCheckpointSaver[Any] | None,
    ) -> None:
        self._get_llm_with_tools = get_llm_with_tools
        self._tools = tools
        self._build_system_context = build_system_context
        self._chat_history_builder = chat_history_builder
        self._checkpointer = checkpointer
        self._synchronization_node = synchronization_node

    def build(self) -> AgentCompiledGraph:
        """Compile and return the graph, ready to run."""
        agent_node = AgentNode(
            get_llm_with_tools=self._get_llm_with_tools,
            build_system_context=self._build_system_context,
            chat_history_builder=self._chat_history_builder,
        )

        return _compile_graph(
            agent_node, self._tools, self._synchronization_node, self._checkpointer
        )


class WorkerGraphFactory:
    """Builds the execution graph for one-shot worker agents."""

    def __init__(
        self,
        *,
        llm_with_tools: RetryRunnable,
        tools: list[BaseTool],
        build_system_context: BuildSystemContext,
        synchronization_node: BaseNode | None = None,
    ) -> None:
        self._llm_with_tools = llm_with_tools
        self._tools = tools
        self._build_system_context = build_system_context
        self._synchronization_node = synchronization_node

    def build(self) -> AgentCompiledGraph:
        """Compile and return the worker graph, ready to run."""
        agent_node = AgentNode(
            get_llm_with_tools=lambda state: self._llm_with_tools,
            build_system_context=self._build_system_context,
            chat_history_builder=None,
        )

        return _compile_graph(agent_node, self._tools, self._synchronization_node)
