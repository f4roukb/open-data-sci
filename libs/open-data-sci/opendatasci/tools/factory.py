"""Tool factory: assemble the main agent's tool set, and its subsets for each mode."""

from enum import StrEnum, auto
from pathlib import Path

from langchain_core.tools import BaseTool

from opendatasci.communication.base import BaseCrossSessionCommunicationManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.base import BaseContextStore
from opendatasci.human_inputs.human_approval import HumanApprovalManager
from opendatasci.python_env.base import BasePythonEnv
from opendatasci.sandbox.base import BaseSandbox, BaseSandboxFactory
from opendatasci.skills import BaseSkillStore
from opendatasci.tasks.base import BackgroundTaskManagerBase
from opendatasci.tasks.desktop_task_manager import BackgroundTaskManager, worker_outputs_dir
from opendatasci.tools.coding import (
    create_cli_tools,
    create_code_verification_tools,
    create_coding_tools,
)
from opendatasci.tools.dataset_info import create_data_context_tools
from opendatasci.tools.files import create_file_tools
from opendatasci.tools.media import create_media_tools
from opendatasci.tools.messaging import create_messaging_tools
from opendatasci.tools.modes import create_mode_tools
from opendatasci.tools.python_env import create_python_env_tools
from opendatasci.tools.skills import create_skill_tools
from opendatasci.tools.tasks import create_task_management_tools, create_task_tools
from opendatasci.tools.user_interaction import create_user_interaction_tools
from opendatasci.tools.web import create_web_tools
from opendatasci.tools.workspace import create_workspace_tools
from opendatasci.workspace.base import BaseWorkspace
from opendatasci.workspace.desktop import DesktopWorkspace


class ToolName(StrEnum):
    """Canonical names for all agent tools."""

    EXECUTE_PYTHON_CODE = auto()
    EXECUTE_CLI_COMMAND = auto()
    LIST_PYTHON_LIBS = auto()
    INSTALL_PYTHON_PACKAGES = auto()
    LOAD_SKILL = auto()
    LIST_SKILLS = auto()
    SWITCH_AGENTIC_MODE = auto()
    EXIT_PLAN_MODE = auto()
    EXIT_SELF_REVIEW_MODE = auto()
    TASK = auto()
    CHECK_TASK = auto()
    LIST_TASKS = auto()
    STOP_TASK = auto()
    MONITOR_TASK = auto()
    READ_DATASET_INFO = auto()
    UPDATE_DATASET_INFO = auto()
    PROFILE_DATASET = auto()
    LIST_WORKSPACE_FILES = auto()
    RENDER_IMAGE = auto()
    WEB_SEARCH = auto()
    FETCH_URL = auto()
    ASK_USER_MCQ = auto()
    VERIFY_PYTHON_CODE = auto()
    READ_FILE = auto()
    EDIT_FILE = auto()
    WRITE_FILE = auto()
    LIST_AGENTS = auto()
    MESSAGE_AGENT = auto()


def create_execution_mode_tools(
    workspace: BaseWorkspace,
    sandbox: BaseSandbox,
    context_store: BaseContextStore | None,
    sandbox_factory: BaseSandboxFactory,
    skill_store: BaseSkillStore,
    session_id: str | None = None,
    datasci_config: OpenDataSciConfig | None = None,
    background_task_manager: BackgroundTaskManagerBase | None = None,
    cross_session_manager: BaseCrossSessionCommunicationManager | None = None,
    python_env: BasePythonEnv | None = None,
) -> list[BaseTool]:
    """Return the main agent's full tool set — the default, execution-mode list.

    This is the superset every other main-agent tool list is derived from:
    pass the result to ``create_plan_mode_tools`` /
    ``create_self_review_mode_tools`` to get the subset the LLM should see once
    it has switched into that mode, and keep this full list bound to the
    graph's tool-executing node so it can still run whichever tool the model
    actually called (e.g. ``exit_plan_mode``, which never appears in the
    execution-mode list itself).

    With a *cross_session_manager*, the agent can also list and message the
    other agents in its workspace. With a *python_env*, it can install packages
    into it; without one, the sandbox's libraries are fixed and it can list them.

    *datasci_config* and *background_task_manager* default to fresh instances
    when the caller has none to share.
    """
    datasci_config = datasci_config or OpenDataSciConfig()
    if background_task_manager is None:
        background_task_manager = BackgroundTaskManager(
            output_root=worker_outputs_dir(datasci_config.opendatasci_mode)
        )
    agent_messaging = cross_session_manager is not None
    tools: list[BaseTool] = [
        *create_coding_tools(
            sandbox,
            background_task_manager=background_task_manager,
            list_packages=python_env is None,
        ),
        # A single manager instance is shared by every tool that supports human approval.
        *create_cli_tools(sandbox, approval_manager=HumanApprovalManager(datasci_config)),
        *create_data_context_tools(context_store, sandbox),
        *create_skill_tools(skill_store),
        *create_file_tools(workspace, agent_messaging=agent_messaging),
    ]
    if isinstance(workspace, DesktopWorkspace):
        workspace_path = Path(workspace.get_reference())
        tools.extend(create_workspace_tools(workspace_path))
        if datasci_config.enable_image_rendering:
            tools.extend(create_media_tools(workspace_path))
    if cross_session_manager is not None:
        tools.extend(create_messaging_tools(cross_session_manager))
    if python_env is not None:
        tools.extend(create_python_env_tools(python_env))
    tools.extend(create_code_verification_tools(datasci_config))
    tools.extend(create_mode_tools(skill_store, context_store, session_id))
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


def create_plan_mode_tools(execution_tools: list[BaseTool]) -> list[BaseTool]:
    """Return the tool subset the LLM should see while in Plan Mode.

    Derived from *execution_tools* (see ``create_execution_mode_tools``):
    drops ``task`` (no delegating out of plan mode) and
    ``switch_agentic_mode``/``exit_self_review_mode`` (only ``exit_plan_mode``
    is a legal way out of this mode).
    """
    excluded = {
        ToolName.TASK,
        ToolName.SWITCH_AGENTIC_MODE,
        ToolName.EXIT_SELF_REVIEW_MODE,
    }
    return [tool for tool in execution_tools if tool.name not in excluded]


def create_self_review_mode_tools(execution_tools: list[BaseTool]) -> list[BaseTool]:
    """Return the tool subset the LLM should see while in Self-Review Mode.

    Derived from *execution_tools* (see ``create_execution_mode_tools``):
    drops ``task`` and ``switch_agentic_mode``/``exit_plan_mode``
    (only ``exit_self_review_mode`` is a legal way out of this mode).
    """
    excluded = {ToolName.TASK, ToolName.SWITCH_AGENTIC_MODE, ToolName.EXIT_PLAN_MODE}
    return [tool for tool in execution_tools if tool.name not in excluded]
