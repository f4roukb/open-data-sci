from pathlib import Path

from opendatasci.agents.agents import Agent
from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager
from opendatasci.configs import OpenDataSciConfig, OpenDataSciMode
from opendatasci.python_env.desktop import create_desktop_python_env
from opendatasci.workspace.desktop import DesktopWorkspace


def create_agent(
    path: str,
    session_id: str | None = None,
    config: OpenDataSciConfig | None = None,
) -> Agent:
    """Return a fully wired :class:`Agent` for a file or directory on the desktop's filesystem.

    The agent must be used as an async context manager so its sandbox is
    created and closed correctly::

        async with create_agent("/data/sales.csv") as agent:
            async for event in agent.astream(Invocation.from_text("summarise the data")):
                ...

    Resolves the workspace from *path* and, on the desktop, adds agent
    messaging and a managed Python environment; every other dependency is the
    :class:`Agent` default.

    Args:
        path: Path to the data file or workspace directory to load.
        config: LLM provider and model settings. Falls back to the library
            default when omitted.
        session_id: Identifier for this session's context store. Generated
            automatically when omitted.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    workspace = DesktopWorkspace(path)
    config = config or OpenDataSciConfig()
    # Agent messaging and a managed Python environment only make sense on the
    # user's own machine, where agents share it.
    desktop = config.opendatasci_mode is OpenDataSciMode.DESKTOP
    return Agent(
        workspace=workspace,
        session_id=session_id,
        config=config,
        cross_session_manager=(
            DesktopCrossSessionCommunicationManager(Path(workspace.get_reference()))
            if desktop
            else None
        ),
        python_env=create_desktop_python_env(deep_learning=config.deep_learning)
        if desktop
        else None,
    )
