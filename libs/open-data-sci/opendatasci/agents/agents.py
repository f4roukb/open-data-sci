import json
import logging
from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Awaitable, Callable, override

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command, Durability

from opendatasci._utils.fs_utils import session_temp_dir
from opendatasci._utils.graph_utils import next_interrupt
from opendatasci._utils.message_utils import (
    get_final_ai_message,
    get_message_text_content,
    is_final_ai_message,
    to_text_content_blocks,
)
from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci._utils.streaming_utils import format_stream_error
from opendatasci.agents.chat_history import ChatHistoryBuilder
from opendatasci.agents.graphs import AgentCompiledGraph, AgentGraphFactory
from opendatasci.agents.interrupts import ApprovalRequest, InterruptRequest, pending_request
from opendatasci.agents.nodes import SynchronizationNode
from opendatasci.agents.states import AgentState
from opendatasci.communication.base import BaseCrossSessionCommunicationManager, new_agent_id
from opendatasci.computer_use import BaseComputerUseManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.entities.modes import AgentMode
from opendatasci.entities.providers import self_hosted_url
from opendatasci.integrations.base import BaseMCPServerStore
from opendatasci.memory.chat_memory import ChatHistoryCompactor, ChatTurnSummary
from opendatasci.memory.messages import (
    AgentToAgentMessage,
    MessageOrigin,
    TaskMessage,
    UserMessage,
    get_turn_request,
    get_turn_updates,
)
from opendatasci.memory.turn_memory import TurnRewinder
from opendatasci.models.factory import (
    RetryRunnable,
    create_model,
    create_secondary_model,
    with_retry,
)
from opendatasci.notebooks.base import BaseNotebookManager
from opendatasci.prompts.builders import SystemContextBuilder
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.remote_notebooks.base import BaseRemoteNotebookManager
from opendatasci.sandbox.base import BaseStatelessSandbox, BaseStatelessSandboxFactory
from opendatasci.skills.base import BaseSkillStore
from opendatasci.streaming import (
    AgentStreamEvent,
    AgentTurnStreamProcessor,
    ApprovalRequiredEvent,
    ErrorEvent,
    InputRequiredEvent,
    ResponseEvent,
)
from opendatasci.tasks.base import BaseBackgroundTaskManager
from opendatasci.tools.base import ToolOutputQueue, desktop_tool_outputs_inbox
from opendatasci.tools.factory import (
    create_agent_tools,
    mode_tools,
    toggleable_tools,
    warn_about_unknown_tools,
    without_disabled_tools,
)
from opendatasci.tools.mcp import MCPConnections, MCPTool, discover_mcp_tools
from opendatasci.tools.modes import MODE_SPECS, available_modes
from opendatasci.workspace.base import BaseWorkspace

logger = logging.getLogger(__name__)

AGENT_RECURSION_LIMIT: int = 1000


class Invocation(FrozenStrictBaseModel):
    """One message to fold into a single turn, alongside others.

    ``origin`` marks whether this is a background task's output
    (:attr:`MessageOrigin.TASK`), a message from another agent in the
    workspace (:attr:`MessageOrigin.AGENT`), or user-typed text
    (:attr:`MessageOrigin.USER`); each is rendered as a different message
    type so the model can tell them apart. ``content`` follows the same content-block shape as
    :attr:`~langchain_core.messages.BaseMessage.content` (a list of
    ``{"type": ..., ...}`` blocks), not a plain string.
    """

    content: list[dict[str, Any]]
    created_at: datetime
    origin: MessageOrigin = MessageOrigin.USER

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        origin: MessageOrigin = MessageOrigin.USER,
        created_at: datetime | None = None,
    ) -> "Invocation":
        """Build an Invocation from plain text."""
        return cls(
            content=to_text_content_blocks(text),
            created_at=created_at if created_at is not None else datetime.now(timezone.utc),
            origin=origin,
        )


class ConversationTurn(FrozenStrictBaseModel):
    """A turn of a conversation, as the user saw it.

    Attributes:
        user_message: What started the turn: the user's message, or what
            reached the agent in its place (e.g. a background task's result).
        agent_response: The agent's answer, or its updates so far while the turn is
            unanswered.
    """

    user_message: str
    agent_response: str = ""


class Transcript(FrozenStrictBaseModel):
    """What an agent remembers of its conversation, to show it again (e.g. when
    a conversation is resumed).

    Attributes:
        compacted: Whether earlier turns were compacted: they aren't in *turns*.
        turns: The turns the agent remembers, oldest first.
        pending: The question or approval the conversation is paused on, if any.
    """

    compacted: bool = False
    turns: list[ConversationTurn] = []
    pending: InputRequiredEvent | ApprovalRequiredEvent | None = None


class BaseOpenDataSciAgent(ABC):
    """What a caller (the TUI, a service) needs to drive an agent's conversation."""

    @abstractmethod
    def astream(
        self, invocation: Invocation | list[Invocation]
    ) -> AsyncIterator[AgentStreamEvent]: ...

    @abstractmethod
    def resume_with_input(self, answer: str) -> AsyncIterator[AgentStreamEvent]: ...

    @abstractmethod
    def resume_with_approval(self, approved: bool) -> AsyncIterator[AgentStreamEvent]: ...

    @abstractmethod
    async def is_user_input_required(self) -> bool: ...

    @abstractmethod
    async def is_approval_required(self) -> bool: ...

    @abstractmethod
    async def rewind_turn(self) -> None: ...

    @abstractmethod
    async def clear_chat_history(self) -> None: ...

    @abstractmethod
    async def compact_chat_history(self, instructions: str | None = None) -> str: ...

    @abstractmethod
    async def get_transcript(self) -> Transcript: ...

    @property
    @abstractmethod
    def task_manager(self) -> BaseBackgroundTaskManager: ...

    @property
    def cross_session_manager(self) -> BaseCrossSessionCommunicationManager | None:
        """How this agent reaches the other agents in its workspace; ``None`` if it can't.

        Exposed so a caller driving this agent (the TUI) can start a turn when
        another agent's message arrives while this one is idle; mid-turn,
        the agent picks messages up on its own.
        """
        return None

    @property
    def builtin_tools(self) -> dict[str, str]:
        """The built-in tools a user may turn on or off, enabled or not: name to
        short description."""
        return {}

    @property
    def unreachable_mcp_servers(self) -> dict[str, str]:
        """The MCP servers that couldn't be reached when last tried, at startup or
        as a turn started: name to why, e.g. for a frontend to tell the user."""
        return {}


class Agent(BaseOpenDataSciAgent):
    """Data science and machine learning conversational AI agent.

    Must be used as an async context manager; the sandbox is created on entry
    and closed on exit::

        async with Agent(...) as agent:
            async for event in agent.astream(Invocation.from_text("analyse the data")):
                ...

    Every dependency that holds state is passed in, so the same class serves
    a desktop session and a stateless cloud service. On the desktop, prefer
    :func:`~opendatasci.agents.agents_factory.create_desktop_agent`, which wires
    the desktop implementations from a file or directory path.

    Args:
        workspace: The workspace the agent operates on.
        session_id: The conversation, supplied by the caller (e.g. an A2A
            ``contextId``): agents given the same one, with a shared
            *checkpointer*, carry on the same conversation.
        tenant_id: Who the agent works for (on the desktop, the OS user). The
            conversation is keyed by tenant and session, so it is found only by
            agents of the same tenant, whatever session id they use.
        context_store: Store that supplies dataset profiles and notes for the
            active workspace.
        skill_store: Registry that the agent queries to resolve named skills
            at runtime.
        background_task_manager: Tracks background tasks spawned via the ``task``
            tool.
        sandbox_factory: Factory used to create the execution sandbox.
            The sandbox lifetime is tied to the agent's context manager scope.
        checkpointer: Checkpoint backend for graph state.  A conversation
            paused on a question or an approval resumes from it, so a service
            with several replicas needs one they all share.  One with a
            connection to open (e.g. ``AsyncSqliteSaver.from_conn_string(...)``)
            can be given as an async context manager: it's opened with the
            agent and closed after it.  Give it a serializer that knows
            :data:`~opendatasci.agents.states.STATE_TYPES`.
        config: LLM provider and model settings.  Defaults to
            :class:`OpenDataSciConfig` with its built-in defaults.
        tools: Full set of tools available to the agent.  Plan mode and
            self-review mode use this list minus worker-spawning tools.
            Override to restrict capabilities or inject custom tools.
        tool_outputs: Where tools leave what the model gets after their step
            (a loaded skill, an image).  Pass the queue the given *tools* were
            made with; when omitted, the agent makes its own, kept in the
            session's temp folder for a workspace on this machine.
        cross_session_manager: The workspace's agent messaging; the agent binds
            it to its *agent_id*.  ``None`` disables messaging.
        mcp_server_store: Where the agent finds the MCP servers it may use,
            asked at the start of every turn.  ``None`` means no MCP servers;
            ``config.desktop.mcp_servers`` is read only by :func:`create_desktop_agent`.
        python_env: Python environment that code runs in and the agent can
            install packages into.  ``None`` (e.g. when serving agents remotely)
            disables package installation.
        agent_id: How other agents in the workspace address this one.  A new
            short ID (:func:`new_agent_id`) when omitted.
        notebook_manager: The notebooks the agent writes and runs in notebook
            mode; their kernels close with the agent.  ``None`` disables
            notebook mode.
        computer_use_manager: The user's computer, where the agent opens the
            workspace's files in apps and takes screenshots in computer-use mode
            (with the user's approval).  Needs a workspace with a
            ``local_directory``.  ``None`` disables computer-use mode.
        remote_notebook_manager: The user's cloud project, where the agent runs
            whole notebooks with the user's approval (e.g.
            :class:`~opendatasci.remote_notebooks.aws.SageMakerNotebookManager`).
            ``None`` disables it.
        durability: When a turn saves its state to the *checkpointer*:
            ``"async"`` after every step, ``"exit"`` only when the turn ends,
            pauses for the user, fails or is stopped, which saves on writes
            but loses a turn the process dies in.  See LangGraph's
            ``Durability``.
        pull_user_messages: Gives, once each, the messages the user sent while
            the agent works. Awaited after each tool step, so that they reach
            the agent at its next one. With ``None``, they wait for the next
            :meth:`astream`.
    """

    def __init__(
        self,
        workspace: BaseWorkspace,
        *,
        session_id: str,
        tenant_id: str,
        context_store: BaseContextStore,
        skill_store: BaseSkillStore,
        background_task_manager: BaseBackgroundTaskManager,
        sandbox_factory: BaseStatelessSandboxFactory,
        checkpointer: BaseCheckpointSaver[Any]
        | AbstractAsyncContextManager[BaseCheckpointSaver[Any]],
        config: OpenDataSciConfig | None = None,
        tools: list[BaseTool] | None = None,
        tool_outputs: ToolOutputQueue | None = None,
        cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
        mcp_server_store: BaseMCPServerStore | None = None,
        python_env: BasePythonEnv | None = None,
        agent_id: str | None = None,
        notebook_manager: BaseNotebookManager | None = None,
        computer_use_manager: BaseComputerUseManager | None = None,
        remote_notebook_manager: BaseRemoteNotebookManager | None = None,
        durability: Durability = "async",
        pull_user_messages: Callable[[], Awaitable[list[Invocation]]] | None = None,
    ) -> None:
        self.agent_id = agent_id or new_agent_id()
        self._workspace = workspace
        self._session_id = session_id
        self.tenant_id = tenant_id
        self._context_store = context_store
        self._skill_store = skill_store
        self._background_task_manager = background_task_manager
        self._sandbox_factory = sandbox_factory
        self._checkpointer_source = checkpointer
        self._durability: Durability = durability
        self._pull_user_messages = pull_user_messages
        self._config = (config or OpenDataSciConfig()).model_copy(deep=True)
        self._tools = tools
        # MCP tools are (re)discovered every turn rather than bound once at
        # startup — but only when the caller didn't hand us a fixed list.
        self._mcp_server_store = mcp_server_store if tools is None else None
        self._non_mcp_tools: list[BaseTool] = []
        # The tools of the MCP servers available to workers, as last discovered.
        self._worker_mcp_tools: list[BaseTool] = []
        self._builtin_tools: dict[str, str] = {}
        self._cross_session_manager = (
            cross_session_manager.for_agent(self.agent_id)
            if cross_session_manager is not None
            else None
        )
        self._python_env = python_env
        self._notebook_manager = notebook_manager
        self._computer_use_manager = computer_use_manager
        self._remote_notebook_manager = remote_notebook_manager
        # What the tools leave for the model after their step (e.g. screenshots);
        # made on entry when not given, in the session's folder if there is one.
        self._given_tool_outputs = tool_outputs
        # Counts clear_chat_history() calls, so a running turn can tell it was cleared.
        self._clears = 0

    async def __aenter__(self) -> "Agent":
        self._exit_stack = AsyncExitStack()
        try:
            await self._start()
        except BaseException:
            # Close what was opened: there is no __aexit__ after a failed entry.
            await self._exit_stack.aclose()
            raise
        return self

    async def _start(self) -> None:
        self._checkpointer: BaseCheckpointSaver[Any] = (
            self._checkpointer_source
            if isinstance(self._checkpointer_source, BaseCheckpointSaver)
            else await self._exit_stack.enter_async_context(self._checkpointer_source)
        )

        if self._cross_session_manager is not None:
            await self._exit_stack.enter_async_context(self._cross_session_manager)

        self._llm: BaseChatModel = create_model(self._config)
        self._summarizer_llm: BaseChatModel = create_secondary_model(self._config)

        # What tools save for the model goes here, where only this session reads it.
        # Only for a workspace on this machine: elsewhere the session keeps nothing here.
        temp_dir = (
            session_temp_dir(self._session_id)
            if self._workspace.local_directory is not None
            else None
        )
        self._tool_outputs = self._given_tool_outputs or ToolOutputQueue(
            desktop_tool_outputs_inbox(temp_dir, self.agent_id) if temp_dir is not None else None
        )
        self._sandbox: BaseStatelessSandbox = await self._exit_stack.enter_async_context(
            self._sandbox_factory.create(
                workspace=self._workspace.get_reference(), session_temp_dir=temp_dir
            )
        )
        if self._notebook_manager is not None:
            await self._exit_stack.enter_async_context(self._notebook_manager)
        self._mcp_connections = await self._exit_stack.enter_async_context(MCPConnections())

        if self._tools is None:
            builtin_tools = create_agent_tools(
                self._workspace,
                self._sandbox,
                self._context_store,
                self._sandbox_factory,
                skill_store=self._skill_store,
                llm=self._llm,
                secondary_llm=self._summarizer_llm,
                datasci_config=self._config,
                background_task_manager=self._background_task_manager,
                cross_session_manager=self._cross_session_manager,
                python_env=self._python_env,
                notebook_manager=self._notebook_manager,
                computer_use_manager=self._computer_use_manager,
                remote_notebook_manager=self._remote_notebook_manager,
                tool_outputs=self._tool_outputs,
                session_temp_dir=temp_dir,
                worker_mcp_tools=lambda: self._worker_mcp_tools,
            )
            self._builtin_tools = toggleable_tools(builtin_tools)
            warn_about_unknown_tools([*self._config.disabled_tools, *self._config.enabled_tools])
            self._non_mcp_tools = without_disabled_tools(builtin_tools, self._config.disabled_tools)
            self._tools = [*self._non_mcp_tools, *(await self._find_mcp_tools() or [])]

        self._bind_tools(self._tools)

        self._system_context_builder = SystemContextBuilder(
            name=self._config.name,
            provider=self._config.provider,
            agent_messaging=self._cross_session_manager is not None,
            modes=[spec for mode, spec in MODE_SPECS.items() if mode in self._modes],
        )
        self._chat_history_builder = ChatHistoryBuilder(
            summarizer_llm=self._summarizer_llm,
            loop_compactor_llm=self._llm,
            autocompaction_threshold=self._config.autocompaction_threshold,
        )
        self._synchronization_node = SynchronizationNode(
            background_task_manager=self._background_task_manager,
            cross_session_manager=self._cross_session_manager,
            tool_outputs=self._tool_outputs,
            pull_user_messages=self._user_messages_sent_meanwhile,
        )

        self._graph: AgentCompiledGraph = self._build_graph(self._checkpointer)

    async def __aexit__(self, *exc_info: Any) -> None:
        await self._exit_stack.aclose()

    @property
    def task_manager(self) -> BaseBackgroundTaskManager:
        """The task manager tracking this agent's background (``task``, ``run_mode="background"``) work.

        Exposed so a caller driving this agent (the TUI, or a hosted-service
        equivalent) can watch for background-task completions via
        :meth:`BaseBackgroundTaskManager.listen_task_updates`.
        """
        return self._background_task_manager

    @property
    def workspace(self) -> BaseWorkspace:
        """The workspace this agent works in, e.g. for a frontend to show its files."""
        return self._workspace

    @property
    @override
    def builtin_tools(self) -> dict[str, str]:
        """The built-in tools a user may turn on or off, enabled or not: name to
        short description."""
        return self._builtin_tools

    @property
    @override
    def unreachable_mcp_servers(self) -> dict[str, str]:
        """The MCP servers that couldn't be reached when last tried: name to why."""
        return dict(self._mcp_connections.unreachable)

    @property
    @override
    def cross_session_manager(self) -> BaseCrossSessionCommunicationManager | None:
        """This agent's messaging with the other agents in its workspace, if any."""
        return self._cross_session_manager

    @property
    def _thread_key(self) -> str:
        # JSON, so no two (tenant, session) pairs give the same key.
        return json.dumps([self.tenant_id, self._session_id])

    @property
    def _graph_config(self) -> RunnableConfig:
        """The session's conversation in the checkpointer: keyed by tenant and
        session, so agents of one session share it and tenants never do."""
        return {
            "recursion_limit": AGENT_RECURSION_LIMIT,
            "configurable": {"thread_id": self._thread_key},
        }

    @property
    def graph(self) -> AgentCompiledGraph:
        """The compiled LangGraph graph that runs the agent's turns."""
        return self._graph

    def _get_active_llm_with_tools(self, state: AgentState) -> RetryRunnable:
        return self._llms_by_mode[state.mode]

    def _build_system_context(self, state: AgentState) -> list[SystemMessage]:
        return self._system_context_builder.build(
            MODE_SPECS[state.mode], unreachable_mcp_servers=list(self.unreachable_mcp_servers)
        )

    async def _find_mcp_tools(self) -> list[BaseTool] | None:
        """The agent's tools of the store's servers; ``None`` (logged) when that
        fails. Also updates the workers' ones, which the next workers get."""
        if self._mcp_server_store is None:
            return []
        try:
            servers = await self._mcp_server_store.list_servers()
            tools = await discover_mcp_tools(servers, self._mcp_connections)
        except Exception:
            logger.exception("Failed to discover MCP tools")
            return None
        mcp_tools = [tool for tool in tools if isinstance(tool, MCPTool)]
        self._worker_mcp_tools = [tool for tool in mcp_tools if tool.server.for_workers]
        return [tool for tool in mcp_tools if tool.server.for_agent]

    async def _discover_mcp_tools(self) -> None:
        """Re-discover MCP tools and rebind them if the available set changed.

        Called at the start of every turn, not just once at startup — servers
        and their tools can change between turns, so discovery has to happen
        regularly to pick that up. A no-op when the caller supplied a fixed
        ``tools=`` list or no MCP server store. A failed discovery pass keeps
        the previous tool set rather than breaking the turn.
        """
        if self._mcp_server_store is None:
            return
        mcp_tools = await self._find_mcp_tools()
        if mcp_tools is None:
            return

        assert self._tools is not None  # set in __aenter__ before any turn can run

        # A tool's server is compared too: its modes may change, not its tools.
        def by_name(tools: list[BaseTool]) -> list[tuple[str, MCPServerSpec]]:
            pairs = [(t.name, t.server) for t in tools if isinstance(t, MCPTool)]
            return sorted(pairs, key=lambda pair: pair[0])

        if by_name(self._tools) == by_name(mcp_tools):
            return

        self._bind_tools([*self._non_mcp_tools, *mcp_tools])
        self._graph = self._build_graph(self._checkpointer)

    def _bind_tools(self, tools: list[BaseTool]) -> None:
        """Make *tools* the agent's, and bind each mode's subset of them to the LLM."""
        self._tools = tools
        self._modes = available_modes(tools)
        self._llms_by_mode = {
            mode: with_retry(self._llm.bind_tools(mode_tools(tools, mode))) for mode in AgentMode
        }

    def _build_graph(self, checkpointer: BaseCheckpointSaver[Any] | None) -> AgentCompiledGraph:
        return AgentGraphFactory(
            get_llm_with_tools=self._get_active_llm_with_tools,
            tools=self._tools,  # type: ignore[arg-type]
            build_system_context=self._build_system_context,
            chat_history_builder=self._chat_history_builder,
            checkpointer=checkpointer,
            synchronization_node=self._synchronization_node,
        ).build()

    @classmethod
    def _message_from_invocation(cls, item: Invocation) -> BaseMessage:
        match item.origin:
            case MessageOrigin.USER:
                return UserMessage(content=item.content, created_at=item.created_at)
            case MessageOrigin.TASK:
                return TaskMessage(content=item.content, created_at=item.created_at)
            case MessageOrigin.AGENT:
                return AgentToAgentMessage(content=item.content, created_at=item.created_at)
            case _:
                raise ValueError(f"Invocation.origin={item.origin!r} is not valid for astream()")

    @classmethod
    def _prepare_batch_messages(cls, items: list[Invocation]) -> list[BaseMessage]:
        return [cls._message_from_invocation(item) for item in items]

    async def _user_messages_sent_meanwhile(self) -> list[BaseMessage]:
        if self._pull_user_messages is None:
            return []
        return self._prepare_batch_messages(await self._pull_user_messages())

    @classmethod
    def _pending_request(cls, graph_state: Any) -> InterruptRequest | None:
        interrupt = next_interrupt(graph_state)
        return pending_request(interrupt.value) if interrupt is not None else None

    async def _answer(self, answer: str | bool) -> Command[Any]:
        """The graph input giving *answer*, a ``bool`` for an approval, to the
        pending request, and to no other tool waiting for the user."""
        interrupt = next_interrupt(await self._graph.aget_state(self._graph_config))
        if interrupt is None:
            raise RuntimeError(
                "no interrupt is currently pending; call astream() to run a turn instead"
            )
        is_approval = isinstance(pending_request(interrupt.value), ApprovalRequest)
        if is_approval != isinstance(answer, bool):
            expected = "resume_with_approval()" if is_approval else "resume_with_input()"
            raise RuntimeError(f"a different kind of input is pending; call {expected} instead")
        return Command(resume={interrupt.id: answer})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @override
    async def astream(
        self, invocation: Invocation | list[Invocation]
    ) -> AsyncIterator[AgentStreamEvent]:
        """Stream a response to *invocation*, yielding :class:`AgentStreamEvent` objects.

        Starts (or continues) a turn. A list of :class:`Invocation` is **not**
        several separate requests — it is one request whose items are all folded
        into a single turn, producing exactly one response.

        Each item's :attr:`~Invocation.origin` decides how it's rendered:
        :attr:`MessageOrigin.TASK` becomes a :class:`TaskMessage`,
        :attr:`MessageOrigin.USER` (the default) becomes a :class:`UserMessage`.
        A caller that already drained its own task manager (e.g. one backed by
        an external queue/broker) can build ``Invocation``s with
        ``origin=MessageOrigin.TASK`` itself and pass them in here directly,
        ahead of any user text — the same channel user input travels through,
        just tagged differently. This method does not drain :attr:`task_manager`
        on its own at turn start — a background task's result reaches the
        model either through a caller-supplied item like this, or through the
        agent's own mid-turn draining once a tool call returns, never both.

        A turn that was interrupted (its stream cancelled, or the process ended)
        stays in the conversation: the agent sees what it had done when it gets
        *invocation*. Call :meth:`rewind_turn` first to drop it instead.

        Raises :class:`RuntimeError` if the agent is currently paused awaiting a
        response to an :class:`~opendatasci.streaming.InputRequiredEvent` or
        :class:`~opendatasci.streaming.ApprovalRequiredEvent` — resume it with
        :meth:`resume_with_input` or :meth:`resume_with_approval` instead.
        """
        if await self.is_user_input_required():
            raise RuntimeError(
                "the agent is awaiting a response to a pending question or approval "
                "request; call resume_with_input() or resume_with_approval() instead"
            )
        await self._discover_mcp_tools()
        await self._summarize_unsummarized_turn()
        items = invocation if isinstance(invocation, list) else [invocation]

        graph_input: Any = {
            "messages": [
                *await self._results_of_interrupted_tools(),
                *type(self)._prepare_batch_messages(items),
            ],
            "active_skills": [],
            "active_skill_files": [],
            "mode": await self._starting_mode(),
        }

        async for event in self._stream_turn(graph_input):
            yield event

    async def _results_of_interrupted_tools(self) -> list[ToolMessage]:
        """A result for each tool the last turn was interrupted in: providers
        refuse a conversation in which a tool call has none."""
        state = await self._graph.aget_state(self._graph_config)
        messages: list[BaseMessage] = state.values.get("messages", [])
        answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
        return [
            ToolMessage("Interrupted before it finished.", tool_call_id=call["id"], status="error")
            for message in messages
            if isinstance(message, AIMessage)
            for call in message.tool_calls
            if call["id"] not in answered
        ]

    async def _starting_mode(self) -> AgentMode:
        """The mode a new turn starts in: the last turn's if it lasts across turns
        (carrying on in the notebook, or on the desktop) and the agent still has it."""
        state = await self._graph.aget_state(self._graph_config)
        mode: AgentMode = state.values.get("mode", AgentMode.EXECUTION)
        lasts = mode in self._modes and MODE_SPECS[mode].lasts_across_turns
        return mode if lasts else AgentMode.EXECUTION

    async def _summarize_unsummarized_turn(self) -> None:
        """Summarize the conversation's last turn if no summary of it is pending:
        the agent that answered it (e.g. before a restart) kept that summary in
        memory. The next turn records it, as it would have."""
        if self._chat_history_builder.has_pending_tasks:
            return
        snapshot = await self._graph.aget_state(self._graph_config)
        messages = snapshot.values.get("messages", [])
        if messages and is_final_ai_message(messages[-1]):
            self._chat_history_builder.schedule_turn_summarization(messages)

    @override
    async def resume_with_input(self, answer: str) -> AsyncIterator[AgentStreamEvent]:
        """Answer a pending :class:`~opendatasci.streaming.InputRequiredEvent` with *answer*.

        Raises :class:`RuntimeError` if the agent isn't currently paused on a
        free-text/choice question.
        """
        async for event in self._stream_turn(await self._answer(answer)):
            yield event

    @override
    async def resume_with_approval(self, approved: bool) -> AsyncIterator[AgentStreamEvent]:
        """Answer a pending :class:`~opendatasci.streaming.ApprovalRequiredEvent` with *approved*.

        Raises :class:`RuntimeError` if the agent isn't currently paused on a
        command-approval request.
        """
        async for event in self._stream_turn(await self._answer(approved)):
            yield event

    @override
    async def is_user_input_required(self) -> bool:
        """True iff the agent is paused awaiting the user's answer to a pending question or approval request."""
        return next_interrupt(await self._graph.aget_state(self._graph_config)) is not None

    @override
    async def is_approval_required(self) -> bool:
        """True iff the pending request is a command approval, answered with :meth:`resume_with_approval`."""
        request = self._pending_request(await self._graph.aget_state(self._graph_config))
        return isinstance(request, ApprovalRequest)

    async def _stream_turn(self, graph_input: Any) -> AsyncIterator[AgentStreamEvent]:
        clears = self._clears
        try:
            async for event in self._stream_graph(graph_input, clears):
                yield event
        finally:
            if self._clears != clears:
                # Cleared while this turn ran: delete what it wrote after the clear.
                await self._checkpointer.adelete_thread(self._thread_key)

    async def _stream_graph(self, graph_input: Any, clears: int) -> AsyncIterator[AgentStreamEvent]:
        config = self._graph_config
        processor = AgentTurnStreamProcessor()

        try:
            async for event in self._graph.astream_events(
                graph_input, version="v2", config=config, durability=self._durability
            ):
                if self._clears != clears:
                    return
                for stream_event in processor.process_event(event):  # type: ignore[arg-type]
                    yield stream_event
        except Exception as exc:
            server = self_hosted_url(self._config.provider, self._config.llm_server_base_url)
            yield ErrorEvent(content=format_stream_error(exc, server))
            return
        if self._clears != clears:
            return

        graph_state = await self._graph.aget_state(config)
        request = self._pending_request(graph_state)
        if isinstance(request, ApprovalRequest):
            yield ApprovalRequiredEvent(
                command=request.command, description=request.description, heads_up=request.heads_up
            )
            return
        if request is not None:
            yield InputRequiredEvent(content=request.question, choices=request.choices)
            return

        completed_turn_messages = graph_state.values["messages"]
        final_ai_msg = get_final_ai_message(completed_turn_messages)
        final_response = get_message_text_content(final_ai_msg).strip()

        self._chat_history_builder.schedule_turn_summarization(completed_turn_messages)

        yield ResponseEvent(content=final_response)

    @override
    async def rewind_turn(self) -> None:
        """Remove the last turn from the conversation history."""
        snapshot = await self._graph.aget_state(self._graph_config)
        ongoing_turn_messages = snapshot.values.get("messages", [])
        if not ongoing_turn_messages:
            return
        self._chat_history_builder.cancel_pending_tasks()
        rewinder = TurnRewinder()
        kept_messages = rewinder.rewind_last_turn(ongoing_turn_messages)
        removed = ongoing_turn_messages[len(kept_messages) :]
        if removed:
            await self._graph.aupdate_state(
                self._graph_config,
                {"messages": [RemoveMessage(id=msg.id) for msg in removed]},
            )

    @override
    async def clear_chat_history(self) -> None:
        """Clear all conversation context.

        Drops the conversation history, turn summaries, compaction, active
        skills, mode flags, and any pending interrupt by deleting the session's
        checkpoints (the plan with them), and cancels any in-flight turn
        summarization. A turn still running for this agent writes nothing back
        once it notices.

        The *checkpointer* must support ``adelete_thread``.
        """
        self._chat_history_builder.cancel_pending_tasks()
        self._clears += 1
        await self._checkpointer.adelete_thread(self._thread_key)

    @override
    async def get_transcript(self) -> Transcript:
        """The conversation as the user saw it: the turns the agent remembers
        (those before a compaction are gone), and what it is paused on."""
        snapshot = await self._graph.aget_state(self._graph_config)
        summaries: list[ChatTurnSummary] = snapshot.values.get("turn_summaries", [])
        turns = [
            ConversationTurn(user_message=s.user_message, agent_response=s.agent_response)
            for s in summaries
        ]
        messages: list[BaseMessage] = snapshot.values.get("messages", [])
        if messages:
            turns.append(
                ConversationTurn(
                    user_message=get_turn_request(messages),
                    agent_response=(
                        get_message_text_content(messages[-1])
                        if is_final_ai_message(messages[-1])
                        else get_turn_updates(messages)
                    ),
                )
            )
        request = self._pending_request(snapshot)
        pending: InputRequiredEvent | ApprovalRequiredEvent | None = None
        if isinstance(request, ApprovalRequest):
            pending = ApprovalRequiredEvent(
                command=request.command, description=request.description, heads_up=request.heads_up
            )
        elif request is not None:
            pending = InputRequiredEvent(content=request.question, choices=request.choices)
        return Transcript(
            compacted=snapshot.values.get("chat_history_compaction") is not None,
            turns=turns,
            pending=pending,
        )

    @override
    async def compact_chat_history(self, instructions: str | None = None) -> str:
        """Fold the rolling turn summaries into a single compaction summary.

        Includes any existing compaction, all turn summaries, and the current
        completed turn (if any) in the compaction context. Clears turn summaries
        and replaces any existing compaction with the new one. An ongoing (incomplete)
        turn is left untouched.

        Args:
            instructions: The user's instructions for the compaction, e.g. what to
                keep ("the AUC of each model"). Added to the compaction prompt.

        Returns the compaction text, or a placeholder when there is nothing to compact.
        """
        snapshot = await self._graph.aget_state(self._graph_config)
        turn_summaries = snapshot.values.get("turn_summaries", [])
        existing_compaction = snapshot.values.get("chat_history_compaction", None)
        current_messages = snapshot.values.get("messages", [])

        # Include the current turn only when it is complete.
        completed_messages = (
            current_messages
            if current_messages and is_final_ai_message(current_messages[-1])
            else []
        )

        compactor = ChatHistoryCompactor(self._llm)
        try:
            compaction_summary = await compactor.compact(
                existing_compaction=existing_compaction,
                turn_summaries=turn_summaries,
                completed_messages=completed_messages,
                instructions=instructions,
            )
        except ValueError:
            return "(no conversation to compact)"

        self._chat_history_builder.cancel_pending_tasks()
        updates: dict[str, Any] = {
            "turn_summaries": [],
            "chat_history_compaction": compaction_summary,
        }
        if completed_messages:
            updates["messages"] = [RemoveMessage(id=msg.id) for msg in completed_messages]
        await self._graph.aupdate_state(self._graph_config, updates)
        return compaction_summary.content
