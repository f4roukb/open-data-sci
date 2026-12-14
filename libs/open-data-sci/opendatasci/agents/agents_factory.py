"""The desktop agent: an :class:`Agent` wired with the desktop implementations."""

import getpass
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from opendatasci._utils.fs_utils import SCREENSHOTS_DIR, desktop_session_temp_dir
from opendatasci.agents.agents import Agent
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
from opendatasci.computer_use import create_computer_use_manager
from opendatasci.configs import OpenDataSciConfig, OpenDataSciMode
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.integrations.base import StaticMCPServerStore
from opendatasci.notebooks.desktop import DesktopIPythonNotebookManager
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.sandbox.desktop import DesktopSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks.desktop import DesktopBackgroundTaskManager, worker_outputs_dir
from opendatasci.workspace.base import OPENDATASCI_DIRNAME
from opendatasci.workspace.desktop import WORKSPACE_SKILLS_DIRNAME, DesktopWorkspace


def desktop_tenant_id() -> str:
    """The desktop's single tenant: the OS user, or ``"desktop"`` when unknown."""
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return "desktop"


def create_desktop_agent(
    path: str | Path,
    session_id: str | None = None,
    config: OpenDataSciConfig | None = None,
) -> Agent:
    """Return an :class:`Agent` for a file or directory on the desktop's filesystem.

    The agent must be used as an async context manager so its sandbox is
    created and closed correctly::

        async with create_desktop_agent("/data/sales.csv") as agent:
            async for event in agent.astream(Invocation.from_text("summarise the data")):
                ...

    Everything is kept on the desktop: dataset knowledge in the workspace's
    ``.opendatasci/`` folder, the conversation and its plan in memory. Code
    runs in the SRT sandbox, in a managed Python environment the agent can
    install packages into, and agents in the same workspace can message each
    other. In notebook mode, the agent writes and runs notebooks in the
    workspace's ``opendatasci/notebooks/`` folder. On macOS and on a Linux
    desktop, computer-use mode opens the workspace's files in the user's apps
    and takes screenshots, kept in the session's temporary folder. The agent
    offers the built-in skills, the workspace's own ``.opendatasci/skills/``
    and the configured ``skills_directory``, in increasing precedence.

    Args:
        path: Path to the data file or workspace directory to load.
        session_id: Identifier for this session. Generated automatically
            when omitted.
        config: LLM provider and model settings. Falls back to the library
            default when omitted.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    workspace = DesktopWorkspace(path)
    directory = workspace.local_directory
    config = config or OpenDataSciConfig()
    session_id = session_id or uuid.uuid4().hex
    python_env = create_desktop_python_env(deep_learning=config.deep_learning)
    skill_directories = [
        config.builtin_skills_directory,
        directory / OPENDATASCI_DIRNAME / WORKSPACE_SKILLS_DIRNAME,
        *([config.skills_directory] if config.skills_directory is not None else []),
    ]
    return Agent(
        workspace=workspace,
        session_id=session_id,
        tenant_id=desktop_tenant_id(),
        context_store=DesktopContextStore(workspace_path=directory),
        skill_store=DesktopSkillStore(skill_directories, mode=OpenDataSciMode.DESKTOP),
        background_task_manager=DesktopBackgroundTaskManager(output_root=worker_outputs_dir()),
        sandbox_factory=DesktopSandboxFactory(
            command_timeout=config.desktop_code_exec_timeout, python_env=python_env
        ),
        checkpointer=MemorySaver(),
        config=config,
        cross_session_manager=DesktopCrossSessionCommunicationManager(directory),
        mcp_server_store=StaticMCPServerStore(config.mcp_servers),
        python_env=python_env,
        notebook_manager=DesktopIPythonNotebookManager(
            directory, timeout=config.desktop_notebook_cell_timeout, python_env=python_env
        ),
        computer_use_manager=create_computer_use_manager(
            desktop_session_temp_dir() / SCREENSHOTS_DIR
        ),
    )
