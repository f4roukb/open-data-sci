"""The desktop agent: an :class:`Agent` wired with the desktop implementations."""

import uuid
from pathlib import Path
from typing import Awaitable, Callable

from pydantic import TypeAdapter

from opendatasci._utils.fs_utils import (
    SCREENSHOTS_DIR,
    TASK_UPDATES_INBOX_DIR,
    session_temp_dir,
)
from opendatasci.agents.agents import Agent, Invocation
from opendatasci.agents.desktop_sessions import desktop_tenant_id, open_desktop_checkpointer
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
from opendatasci.computer_use import create_computer_use_manager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.entities.modes import OpenDataSciMode
from opendatasci.inboxes.desktop import DesktopInbox
from opendatasci.integrations.base import StaticMCPServerStore
from opendatasci.notebooks.desktop import DesktopIPythonNotebookManager
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.sandbox.desktop import DesktopSandboxFactory
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks.base import BackgroundTaskUpdate
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore, worker_outputs_dir
from opendatasci.tasks.manager import BackgroundTaskManager
from opendatasci.workspace.base import OPENDATASCI_DIRNAME
from opendatasci.workspace.desktop import WORKSPACE_SKILLS_DIRNAME, DesktopWorkspace


def create_desktop_agent(
    path: str | Path,
    session_id: str | None = None,
    config: OpenDataSciConfig | None = None,
    pull_user_messages: Callable[[], Awaitable[list[Invocation]]] | None = None,
) -> Agent:
    """Return an :class:`Agent` for a file or directory on the desktop's filesystem.

    The agent must be used as an async context manager so its sandbox is
    created and closed correctly::

        async with create_desktop_agent("/data/sales.csv") as agent:
            async for event in agent.astream(Invocation.from_text("summarise the data")):
                ...

    Dataset knowledge is kept in the workspace's ``.opendatasci/`` folder, and
    the conversation in the session's temporary folder. Code runs in a sandbox,
    in a managed Python environment. Agents in the same workspace can message
    each other. Skills come from the built-in ones, the workspace's
    ``.opendatasci/skills/`` and the configured ``skills_directory``: for the same
    name, the last one wins.

    Args:
        path: The data file, or the directory to work in.
        session_id: The conversation to carry on, or the ID of a new one
            (letters, digits, ``_`` and ``-``). A new one when omitted.
        config: The settings. The defaults and the environment's when omitted.
        pull_user_messages: Gives the messages the user sent while the agent
            works, as for :class:`Agent`.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If *config* is for cloud mode.
    """
    config = config or OpenDataSciConfig()
    if config.mode is not OpenDataSciMode.DESKTOP:
        raise ValueError(f"create_desktop_agent needs mode 'desktop', not '{config.mode}'.")
    workspace = DesktopWorkspace(path)
    directory = workspace.local_directory
    desktop = config.desktop
    session_id = session_id or uuid.uuid4().hex
    tenant_id = desktop_tenant_id()
    temp_dir = session_temp_dir(session_id)
    python_env = create_desktop_python_env(
        deep_learning=desktop.deep_learning, operating_system=config.operating_system
    )
    skill_directories = [
        config.builtin_skills_directory,
        directory / OPENDATASCI_DIRNAME / WORKSPACE_SKILLS_DIRNAME,
        *([config.skills_directory] if config.skills_directory is not None else []),
    ]
    return Agent(
        workspace=workspace,
        session_id=session_id,
        tenant_id=tenant_id,
        context_store=DesktopContextStore(workspace_path=directory),
        skill_store=DesktopSkillStore(skill_directories, mode=OpenDataSciMode.DESKTOP),
        background_task_manager=BackgroundTaskManager(
            DesktopBackgroundTaskDetailsStore(output_root=worker_outputs_dir(session_id)),
            updates_inbox=DesktopInbox(
                temp_dir / TASK_UPDATES_INBOX_DIR, TypeAdapter(BackgroundTaskUpdate)
            ),
        ),
        sandbox_factory=DesktopSandboxFactory(
            command_timeout=desktop.code_exec_timeout,
            python_env=python_env,
            allowed_domains=desktop.sandbox_allowed_domains,
            gpu_access=desktop.gpu_access,
            operating_system=config.operating_system,
        ),
        checkpointer=open_desktop_checkpointer(directory, session_id),
        durability="exit",
        config=config,
        cross_session_manager=DesktopCrossSessionCommunicationManager(directory),
        mcp_server_store=StaticMCPServerStore(desktop.mcp_servers),
        python_env=python_env,
        notebook_manager=DesktopIPythonNotebookManager(
            directory,
            timeout=desktop.notebook_cell_timeout,
            python_env=python_env,
            allowed_domains=desktop.sandbox_allowed_domains,
            gpu_access=desktop.gpu_access,
            session_temp_dir=temp_dir,
            operating_system=config.operating_system,
        ),
        computer_use_manager=create_computer_use_manager(
            temp_dir / SCREENSHOTS_DIR, config.operating_system
        ),
        pull_user_messages=pull_user_messages,
    )
