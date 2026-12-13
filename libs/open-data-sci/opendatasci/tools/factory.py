"""Tool factory: assemble the main agent's tool set, and its subsets for each mode."""

from langchain_core.tools import BaseTool

from opendatasci.communication.base import BaseCrossSessionCommunicationManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.human_inputs.human_approval import HumanApprovalManager
from opendatasci.notebooks.base import BaseIPythonNotebookManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseStatelessSandbox, BaseStatelessSandboxFactory
from opendatasci.skills import BaseSkillStore
from opendatasci.tasks.base import BackgroundTaskManagerBase
from opendatasci.tools.coding import ExecuteTool, create_coding_tools
from opendatasci.tools.databases import create_database_tools
from opendatasci.tools.dataset_info import (
    create_profile_dataset_tools,
    create_read_dataset_info_tools,
    create_update_dataset_info_tools,
)
from opendatasci.tools.files import create_file_tools
from opendatasci.tools.media import create_media_tools
from opendatasci.tools.messaging import create_messaging_tools
from opendatasci.tools.modes import (
    ExitNotebookModeTool,
    ExitPlanModeTool,
    ExitSelfReviewModeTool,
    SwitchModeTool,
    create_mode_tools,
)
from opendatasci.tools.notebooks import NOTEBOOK_TOOL_NAMES, create_notebook_tools
from opendatasci.tools.python_env import create_python_env_tools
from opendatasci.tools.skills import create_skill_tools
from opendatasci.tools.tasks import TaskTool, create_task_management_tools, create_task_tools
from opendatasci.tools.user_interaction import create_user_interaction_tools
from opendatasci.tools.web import create_web_tools
from opendatasci.tools.workspace import create_workspace_tools
from opendatasci.workspace.base import BaseWorkspace


def create_execution_mode_tools(
    workspace: BaseWorkspace,
    sandbox: BaseStatelessSandbox,
    context_store: BaseContextStore | None,
    sandbox_factory: BaseStatelessSandboxFactory,
    skill_store: BaseSkillStore,
    background_task_manager: BackgroundTaskManagerBase,
    datasci_config: OpenDataSciConfig | None = None,
    cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
    python_env: BasePythonEnv | None = None,
    notebook_manager: BaseIPythonNotebookManager | None = None,
) -> list[BaseTool]:
    """Return the main agent's full tool set, every mode's tools included.

    This is the superset every other main-agent tool list is derived from:
    pass the result to ``create_default_mode_tools`` /
    ``create_plan_mode_tools`` / ``create_self_review_mode_tools`` /
    ``create_notebook_mode_tools`` to get the subset the LLM should see in
    that mode, and keep this full list bound to the
    graph's tool-executing node so it can still run whichever tool the model
    actually called (e.g. ``exit_plan_mode``, which never appears in the
    execution-mode list itself).

    With a *cross_session_manager*, the agent can also list and message the
    other agents in its workspace. With a *python_env*, it can install packages
    into it; without one, the sandbox's libraries are fixed and it can list them.
    With a *notebook_manager*, it can switch to notebook mode and work in notebooks.

    Tools that work on local files are offered only for a workspace with a
    :attr:`~opendatasci.workspace.base.BaseWorkspace.local_directory`.
    """
    datasci_config = datasci_config or OpenDataSciConfig()
    agent_messaging = cross_session_manager is not None
    approval_manager = HumanApprovalManager(datasci_config)
    tools: list[BaseTool] = [
        *create_coding_tools(
            sandbox,
            background_task_manager=background_task_manager,
            approval_manager=approval_manager,
            list_packages=python_env is None,
        ),
        *create_read_dataset_info_tools(context_store),
        *create_update_dataset_info_tools(context_store),
        *create_skill_tools(skill_store),
        *create_file_tools(workspace, agent_messaging=agent_messaging),
    ]
    if (directory := workspace.local_directory) is not None:
        tools.extend(create_workspace_tools(directory))
        tools.extend(create_profile_dataset_tools(context_store, sandbox))
        if datasci_config.enable_image_rendering:
            tools.extend(create_media_tools(directory))
    if cross_session_manager is not None:
        tools.extend(create_messaging_tools(cross_session_manager))
    if python_env is not None:
        tools.extend(create_python_env_tools(python_env))
        if directory is not None:
            tools.extend(
                create_database_tools(
                    datasci_config.database_connections,
                    workspace_dir=directory,
                    python_env=python_env,
                    timeout=datasci_config.desktop_code_exec_timeout,
                )
            )
    if notebook_manager is not None:
        tools.extend(
            create_notebook_tools(
                notebook_manager,
                background_task_manager=background_task_manager,
                approval_manager=approval_manager,
            )
        )
    tools.extend(create_mode_tools(skill_store, notebooks=notebook_manager is not None))
    tools.extend(
        create_task_tools(
            workspace,
            datasci_config,
            skill_store=skill_store,
            sandbox_factory=sandbox_factory,
            background_task_manager=background_task_manager,
            cross_session_manager=cross_session_manager,
        )
    )
    tools.extend(create_task_management_tools(background_task_manager))
    tools.extend(create_web_tools())
    tools.extend(create_user_interaction_tools())
    return tools


_MODE_EXITS = {
    ExitPlanModeTool.TOOL_NAME,
    ExitSelfReviewModeTool.TOOL_NAME,
    ExitNotebookModeTool.TOOL_NAME,
}
# Only offered in notebook mode.
_NOTEBOOK_MODE_ONLY = NOTEBOOK_TOOL_NAMES | {ExitNotebookModeTool.TOOL_NAME}


def without_disabled_tools(tools: list[BaseTool], disabled: list[str]) -> list[BaseTool]:
    """*tools* minus the *disabled* ones.

    A mode's exit tool goes with ``switch_mode``: kept while a mode can be
    entered, so the agent is never stuck in one, and dropped with it.
    """
    off = set(disabled) - _MODE_EXITS
    if SwitchModeTool.TOOL_NAME in off:
        off |= _MODE_EXITS
    return [tool for tool in tools if tool.name not in off]


def toggleable_tools(tools: list[BaseTool]) -> dict[str, str]:
    """The *tools* a user may turn on or off (the mode exits follow ``switch_mode``),
    by name, each with the first paragraph of its description."""
    return {
        tool.name: " ".join(tool.description.split("\n\n", 1)[0].split())
        for tool in tools
        if tool.name not in _MODE_EXITS
    }


def create_plan_mode_tools(execution_tools: list[BaseTool]) -> list[BaseTool]:
    """Return the tool subset the LLM should see while in Plan Mode.

    Derived from *execution_tools* (see ``create_execution_mode_tools``):
    drops ``task`` (no delegating out of plan mode) and
    ``switch_mode``/``exit_self_review_mode`` (only ``exit_plan_mode``
    is a legal way out of this mode).
    """
    excluded = {
        TaskTool.TOOL_NAME,
        SwitchModeTool.TOOL_NAME,
        ExitSelfReviewModeTool.TOOL_NAME,
        *_NOTEBOOK_MODE_ONLY,
    }
    return [tool for tool in execution_tools if tool.name not in excluded]


def create_self_review_mode_tools(execution_tools: list[BaseTool]) -> list[BaseTool]:
    """Return the tool subset the LLM should see while in Self-Review Mode.

    Derived from *execution_tools* (see ``create_execution_mode_tools``):
    drops ``task`` and ``switch_mode``/``exit_plan_mode``
    (only ``exit_self_review_mode`` is a legal way out of this mode).
    """
    excluded = {
        TaskTool.TOOL_NAME,
        SwitchModeTool.TOOL_NAME,
        ExitPlanModeTool.TOOL_NAME,
        *_NOTEBOOK_MODE_ONLY,
    }
    return [tool for tool in execution_tools if tool.name not in excluded]


def create_default_mode_tools(execution_tools: list[BaseTool]) -> list[BaseTool]:
    """Return the tool subset the LLM sees in execution mode, the default.

    Derived from *execution_tools* (see ``create_execution_mode_tools``):
    drops the notebook tools, which only notebook mode has.
    """
    return [tool for tool in execution_tools if tool.name not in _NOTEBOOK_MODE_ONLY]


def create_notebook_mode_tools(execution_tools: list[BaseTool]) -> list[BaseTool]:
    """Return the tool subset the LLM should see while in Notebook Mode.

    Derived from *execution_tools* (see ``create_execution_mode_tools``):
    code runs in notebook cells, so drops ``execute`` and ``task`` (workers run
    commands), and ``switch_mode`` and the other modes' exits (only
    ``exit_notebook_mode`` is a legal way out of this mode).
    """
    excluded = {
        ExecuteTool.TOOL_NAME,
        TaskTool.TOOL_NAME,
        SwitchModeTool.TOOL_NAME,
        ExitPlanModeTool.TOOL_NAME,
        ExitSelfReviewModeTool.TOOL_NAME,
    }
    return [tool for tool in execution_tools if tool.name not in excluded]
