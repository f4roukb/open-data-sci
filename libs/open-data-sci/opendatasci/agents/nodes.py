import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Any, Awaitable, Callable, Optional
from uuid import UUID

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from opendatasci._utils.image_utils import without_images
from opendatasci._utils.mixins import RenderableMessageMixin
from opendatasci.agents.chat_history import MAX_SHRINK, ChatHistoryBuilder
from opendatasci.agents.states import AgentState
from opendatasci.communication.base import (
    BaseCrossSessionCommunicationManager,
    to_agent_to_agent_message,
)
from opendatasci.memory.messages import AgentMessage
from opendatasci.models._rejections import is_context_overflow, is_image_refusal
from opendatasci.models.factory import RetryRunnable
from opendatasci.tasks.base import (
    BackgroundTaskUpdate,
    BaseBackgroundTaskManager,
    merge_task_updates,
)
from opendatasci.tools.base import ToolOutputQueue

logger = logging.getLogger(__name__)

BuildSystemContext = Callable[[AgentState], list[SystemMessage]]


class BaseNode(ABC):
    """Base class for all agent graph nodes.

    Subclasses implement ``ainvoke()`` as the primary async entry-point.
    ``to_async_callable()`` wraps it as an async callable for use in a graph.
    """

    @abstractmethod
    async def ainvoke(
        self, state: AgentState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        """Async entry-point; must return a partial state dict."""
        ...

    def to_async_callable(
        self,
    ) -> Callable[..., Awaitable[dict[str, Any]]]:
        """Return an async callable that delegates to ``ainvoke()``."""

        async def node_fn(
            state: AgentState, config: Optional[RunnableConfig] = None
        ) -> dict[str, Any]:
            return await self.ainvoke(state, config)

        return node_fn


class AgentNode(BaseNode):
    """Graph node that invokes the LLM and returns the updated message list."""

    def __init__(
        self,
        get_llm_with_tools: Callable[[AgentState], RetryRunnable],
        build_system_context: BuildSystemContext,
        chat_history_builder: ChatHistoryBuilder | None,
    ) -> None:
        self._get_llm_with_tools = get_llm_with_tools
        self._build_system_context = build_system_context
        self._chat_history_builder = chat_history_builder

    async def ainvoke(
        self, state: AgentState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        if self._chat_history_builder is None:
            messages = [
                m.render() if isinstance(m, RenderableMessageMixin) else m for m in state.messages
            ]
            return {"messages": [await self._call_llm(state, messages, config)]}

        summaries, compaction = state.turn_summaries, state.chat_history_compaction
        shrink = 0
        while True:
            context = await self._chat_history_builder.build(
                state.messages, summaries, compaction, plan=state.plan, shrink=shrink
            )
            summaries, compaction = context.turn_summaries, context.chat_history_compaction
            try:
                response = await self._call_llm(state, context.messages, config)
            except Exception as exc:
                if shrink == MAX_SHRINK or not is_context_overflow(exc):
                    raise
                shrink += 1
                logger.info("The context is too long for the model: shrinking it (%s)", exc)
                continue
            return {
                "messages": [response],
                "turn_summaries": summaries,
                "chat_history_compaction": compaction,
            }

    async def _call_llm(
        self, state: AgentState, messages: list[BaseMessage], config: Optional[RunnableConfig]
    ) -> AgentMessage:
        system = self._build_system_context(state)
        llm = self._get_llm_with_tools(state)
        try:
            response = await llm.ainvoke([*system, *messages], config)
        except Exception as exc:
            text_only = without_images(messages)
            if text_only == messages or not is_image_refusal(exc):
                raise
            logger.info("The model can't view images: calling it again without them (%s)", exc)
            response = await llm.ainvoke([*system, *text_only], config)
        return AgentMessage.from_langchain(response)


class SynchronizationNode(BaseNode):
    """Graph node that folds what arrived during a tool step into context
    mid-turn: what the tools left for the model (e.g. screenshots), finished
    background tasks, messages from other agents in the workspace, and those the
    user sent meanwhile."""

    def __init__(
        self,
        background_task_manager: BaseBackgroundTaskManager | None = None,
        cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
        tool_outputs: ToolOutputQueue | None = None,
        pull_user_messages: Callable[[], Awaitable[list[BaseMessage]]] | None = None,
    ) -> None:
        self._background_task_manager = background_task_manager
        self._cross_session_manager = cross_session_manager
        self._tool_outputs = tool_outputs
        self._pull_user_messages = pull_user_messages

    async def ainvoke(
        self, state: AgentState, config: Optional[RunnableConfig] = None
    ) -> dict[str, Any]:
        # The step's own outputs come first, right after its tool results.
        messages: list[Any] = (
            await self._tool_outputs.pull() if self._tool_outputs is not None else []
        )
        updates = (
            await self._background_task_manager.pull_task_updates()
            if self._background_task_manager is not None
            else []
        )
        grouped: dict[UUID, list[BackgroundTaskUpdate]] = defaultdict(list)
        for update in updates:
            grouped[update.task_id].append(update)
        messages.extend(merge_task_updates(group) for group in grouped.values())
        if self._cross_session_manager is not None:
            received = await self._cross_session_manager.receive()
            messages.extend(to_agent_to_agent_message(m) for m in received)
        if self._pull_user_messages is not None:
            messages.extend(await self._pull_user_messages())
        return {"messages": messages} if messages else {}
