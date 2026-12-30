"""Tool factory: assemble the main agent's tool set, and its subsets for each mode."""

import logging
from collections.abc import Callable, Iterable
from difflib import get_close_matches
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from opendatasci._utils.fs_utils import TOOL_RESULTS_DIR
from opendatasci._utils.pydantic_utils import reveal
from opendatasci.communication.base import BaseCrossSessionCommunicationManager
from opendatasci.computer_use import BaseComputerUseManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.entities.modes import AgentMode
from opendatasci.human_inputs.human_approval import HumanApprovalManager
from opendatasci.notebooks.base import BaseNotebookManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.remote_notebooks.base import BaseRemoteNotebookManager
from opendatasci.sandbox.base import BaseStatelessSandbox, BaseStatelessSandboxFactory
from opendatasci.skills import BaseSkillStore
from opendatasci.tasks.base import BaseBackgroundTaskManager
from opendatasci.tools.base import OpenDataSciBaseTool, ToolOutputQueue
from opendatasci.tools.computer_use import create_computer_use_tools
from opendatasci.tools.databases import create_database_tools
from opendatasci.tools.dataset_info import (
    create_profile_dataset_tools,
    create_read_dataset_info_tools,
    create_update_dataset_info_tools,
)
from opendatasci.tools.files import ViewImageTool
from opendatasci.tools.mcp import MCPTool
from opendatasci.tools.messaging import create_messaging_tools
from opendatasci.tools.modes import (
    DEFAULT_MODES,
    MODE_EXIT_TOOLS,
    MODE_SPECS,
    SwitchModeTool,
    create_mode_tools,
)
from opendatasci.tools.notebooks import create_notebook_tools
from opendatasci.tools.python_env import create_python_env_tools
from opendatasci.tools.remote_notebooks import create_remote_notebook_tools
from opendatasci.tools.shared import create_shared_tools
from opendatasci.tools.tasks import create_task_management_tools, create_task_tools
from opendatasci.tools.user_interaction import create_user_interaction_tools
from opendatasci.workspace.base import BaseWorkspace

logger = logging.getLogger(__name__)


def create_agent_tools(
    workspace: BaseWorkspace,
    sandbox: BaseStatelessSandbox,
    context_store: BaseContextStore | None,
    sandbox_factory: BaseStatelessSandboxFactory,
    skill_store: BaseSkillStore,
    background_task_manager: BaseBackgroundTaskManager,
    tool_outputs: ToolOutputQueue,
    session_temp_dir: Path | None,
    llm: BaseChatModel,
    secondary_llm: BaseChatModel,
    datasci_config: OpenDataSciConfig | None = None,
    cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
    python_env: BasePythonEnv | None = None,
    notebook_manager: BaseNotebookManager | None = None,
    computer_use_manager: BaseComputerUseManager | None = None,
    remote_notebook_manager: BaseRemoteNotebookManager | None = None,
    worker_mcp_tools: Callable[[], list[BaseTool]] = lambda: [],
) -> list[BaseTool]:
    """Return the main agent's full tool set, every mode's tools included.

    :func:`mode_tools` gives the subset the model sees in each mode. Bind this
    full list to the graph's tool-executing node.

    Workers run on *llm*, the config's primary model; *secondary_llm*, its
    secondary one, explains to the user the commands that need their approval.

    With a *cross_session_manager*, the agent can also list and message the
    other agents in its workspace. With a *python_env*, it can install packages
    into it; without one, the sandbox's libraries are fixed and it can list them.
    With a *notebook_manager*, it can switch to notebook mode and work in notebooks.
    With a *computer_use_manager* and a local workspace, it can switch to
    computer-use mode, open the workspace's files in the user's apps and take
    screenshots. With a *remote_notebook_manager*, it can run notebooks in the user's
    cloud project, each with their approval.

    What tools give the model after their step (a loaded skill, an image, a
    screenshot) reaches it through *tool_outputs*: pass the agent's queue.

    Tools save their results (``fetch_url``'s downloads) in *session_temp_dir*,
    a folder no other session may read, and the file tools can read them there.
    Create *sandbox* with the same folder, so that code can too. With ``None``
    (the session keeps nothing on this machine), no tool saves results.

    *worker_mcp_tools* returns the MCP tools each worker gets, asked when it starts.

    Tools that work on local files are offered only for a workspace with a
    :attr:`~opendatasci.workspace.base.BaseWorkspace.local_directory`.
    """
    datasci_config = datasci_config or OpenDataSciConfig()
    results_dir = session_temp_dir / TOOL_RESULTS_DIR if session_temp_dir is not None else None
    approval_manager = HumanApprovalManager(secondary_llm)
    tools: list[BaseTool] = [
        *create_shared_tools(
            workspace,
            sandbox,
            skill_store,
            tool_outputs,
            session_temp_dir,
            datasci_config.fetch_url_credentials,
            agent_messaging=cross_session_manager is not None,
            list_packages=python_env is None,
            background_task_manager=background_task_manager,
            approval_manager=approval_manager,
        ),
        *create_read_dataset_info_tools(context_store),
        *create_update_dataset_info_tools(context_store),
    ]
    if (directory := workspace.local_directory) is not None:
        tools.extend(create_profile_dataset_tools(context_store, sandbox))
        tools.append(
            ViewImageTool(
                workspace=workspace,
                tool_outputs=tool_outputs,
                readable_dirs=(results_dir,) if results_dir is not None else (),
            )
        )
    if cross_session_manager is not None:
        tools.extend(create_messaging_tools(cross_session_manager))
    if python_env is not None:
        tools.extend(create_python_env_tools(python_env, approval_manager))
        if directory is not None:
            tools.extend(
                create_database_tools(
                    reveal(datasci_config.desktop.database_connections),
                    workspace_dir=directory,
                    python_env=python_env,
                    timeout=datasci_config.desktop.code_exec_timeout,
                )
            )
    modes = set(DEFAULT_MODES)
    if notebook_manager is not None:
        modes.add(AgentMode.NOTEBOOK)
        tools.extend(
            create_notebook_tools(
                notebook_manager,
                background_task_manager=background_task_manager,
                approval_manager=approval_manager,
            )
        )
    if remote_notebook_manager is not None:
        tools.extend(
            create_remote_notebook_tools(
                remote_notebook_manager,
                workspace=workspace,
                background_task_manager=background_task_manager,
                approval_manager=approval_manager,
            )
        )
    if computer_use_manager is not None and directory is not None:
        modes.add(AgentMode.COMPUTER_USE)
        tools.extend(
            create_computer_use_tools(
                computer_use_manager,
                workspace_dir=directory,
                approval_manager=approval_manager,
                tool_outputs=tool_outputs,
            )
        )
    tools.extend(create_mode_tools(skill_store, tool_outputs, modes))
    tools.extend(
        create_task_tools(
            workspace,
            datasci_config,
            llm,
            skill_store=skill_store,
            sandbox_factory=sandbox_factory,
            background_task_manager=background_task_manager,
            cross_session_manager=cross_session_manager,
            session_temp_dir=session_temp_dir,
            mcp_tools=worker_mcp_tools,
        )
    )
    tools.extend(create_task_management_tools(background_task_manager))
    tools.extend(create_user_interaction_tools())
    return tools


def mode_tools(tools: list[BaseTool], mode: AgentMode) -> list[BaseTool]:
    """The subset of *tools* (see :func:`create_agent_tools`) the model sees in *mode*.

    Without the tools of the other modes, those the mode goes without, and those
    of MCP servers that are off in it. Outside execution mode there is no
    ``switch_mode``: the mode's exit tool is the only way out.
    """
    hidden = set(MODE_SPECS[mode].excluded_tools)
    for other, spec in MODE_SPECS.items():
        if other is not mode:
            hidden |= spec.own_tools
            if spec.exit_tool is not None:
                hidden.add(spec.exit_tool)
    if mode is not AgentMode.EXECUTION:
        hidden.add(SwitchModeTool.TOOL_NAME)
    return [
        tool
        for tool in tools
        if tool.name not in hidden
        and not (isinstance(tool, MCPTool) and mode not in tool.server.modes)
    ]


def without_disabled_tools(tools: list[BaseTool], disabled: list[str]) -> list[BaseTool]:
    """*tools* minus the *disabled* ones.

    A mode's exit tool goes with ``switch_mode``: kept while a mode can be
    entered, so the agent is never stuck in one, and dropped with it.
    """
    off = set(disabled) - MODE_EXIT_TOOLS
    if SwitchModeTool.TOOL_NAME in off:
        off |= MODE_EXIT_TOOLS
    return [tool for tool in tools if tool.name not in off]


def warn_about_unknown_tools(names: Iterable[str]) -> None:
    """Log those of *names*, from the ``disabled_tools`` and ``enabled_tools``
    settings, that no built-in tool has: a typo there would go unnoticed. Not an
    error, so that a config naming a tool of another version still loads."""
    known, pending = set(), list(OpenDataSciBaseTool.__subclasses__())
    while pending:
        tool_class = pending.pop()
        known.add(getattr(tool_class, "TOOL_NAME", None))
        pending.extend(tool_class.__subclasses__())
    for name in names:
        if name not in known:
            similar = get_close_matches(name, filter(None, known), n=1)
            hint = f" Did you mean {similar[0]!r}?" if similar else ""
            logger.warning("disabled_tools/enabled_tools: no tool is called %r.%s", name, hint)


def toggleable_tools(tools: list[BaseTool]) -> dict[str, str]:
    """The *tools* a user may turn on or off (the mode exits follow ``switch_mode``),
    by name, each with the first paragraph of its description."""
    return {
        tool.name: " ".join(tool.description.split("\n\n", 1)[0].split())
        for tool in tools
        if tool.name not in MODE_EXIT_TOOLS
    }
