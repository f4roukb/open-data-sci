"""The tools the main agent and its workers both have."""

from pathlib import Path

from langchain_core.tools import BaseTool

from opendatasci._utils.fs_utils import TOOL_RESULTS_DIR
from opendatasci._utils.pydantic_utils import reveal
from opendatasci.configs import OpenDataSciConfig
from opendatasci.human_inputs.human_approval import BaseHumanApprovalManager
from opendatasci.sandbox.base import BaseStatelessSandbox
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tasks.base import BaseBackgroundTaskManager
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.coding import create_coding_tools
from opendatasci.tools.files import GrepTool, create_file_tools
from opendatasci.tools.skills import create_skill_tools
from opendatasci.tools.web import create_web_tools
from opendatasci.tools.workspace import create_workspace_tools
from opendatasci.workspace.base import BaseWorkspace


def create_shared_tools(
    workspace: BaseWorkspace,
    sandbox: BaseStatelessSandbox,
    skill_store: BaseSkillStore,
    tool_outputs: ToolOutputQueue,
    session_temp_dir: Path | None,
    datasci_config: OpenDataSciConfig,
    *,
    agent_messaging: bool,
    list_packages: bool,
    background_task_manager: BaseBackgroundTaskManager | None = None,
    approval_manager: BaseHumanApprovalManager | None = None,
) -> list[BaseTool]:
    """Running commands, files, skills and the web: add a tool here to give it to
    the main agent and to workers.

    The arguments are what differs between them: workers have no
    *background_task_manager* and no *approval_manager*, and always list the
    sandbox's packages, as they can't install any.

    The web tools are offered only for a workspace with a
    :attr:`~opendatasci.workspace.base.BaseWorkspace.local_directory`, not in
    the cloud: what ``fetch_url`` saves stays on this machine, in
    *session_temp_dir*. Without one, no tool saves results.
    """
    directory = workspace.local_directory
    results_dir = (
        session_temp_dir / TOOL_RESULTS_DIR
        if directory is not None and session_temp_dir is not None
        else None
    )
    tools: list[BaseTool] = [
        *create_coding_tools(
            sandbox,
            background_task_manager=background_task_manager,
            approval_manager=approval_manager,
            list_packages=list_packages,
        ),
        *create_skill_tools(skill_store, tool_outputs),
        *create_file_tools(
            workspace,
            agent_messaging=agent_messaging,
            readable_dirs=(results_dir,) if results_dir is not None else (),
        ),
    ]
    if directory is not None:
        tools.extend(create_workspace_tools(directory))
        tools.append(GrepTool(workspace_path=directory))
    if results_dir is not None:
        tools.extend(
            create_web_tools(results_dir, credentials=reveal(datasci_config.fetch_url_credentials))
        )
    return tools
