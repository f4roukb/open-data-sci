import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from opendatasci._utils.package_extras_utils import is_deep_learning_extra_active
from opendatasci.agents.agents import Agent
from opendatasci.communication.local import LocalCrossSessionCommunicationManager
from opendatasci.configs import OpenDataSciConfig
from opendatasci.context.local import LocalContextStore
from opendatasci.environment.local import create_local_environment
from opendatasci.sandbox.srt import SRTSandboxFactory
from opendatasci.skills.local import LocalSkillStore
from opendatasci.workspace.local import LocalWorkspace


def create_agent(
    path: str,
    session_id: str | None = None,
    config: OpenDataSciConfig | None = None,
) -> Agent:
    """Return a fully wired :class:`Agent` for a local file or directory.

    The agent must be used as an async context manager so its sandbox is
    created and closed correctly::

        async with create_agent("/data/sales.csv") as agent:
            async for event in agent.astream(Invocation.from_text("summarise the data")):
                ...

    Resolves the workspace, sandbox factory, skill store, and persistence
    stores from *path*, then constructs and returns an agent ready to enter.

    Args:
        path: Path to the data file or workspace directory to load.
        config: LLM provider and model settings. Falls back to the library
            default when omitted.
        session_id: Identifier for this session's context store. Generated
            automatically when omitted.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    workspace = LocalWorkspace(path)

    workspace_path = workspace.get_reference()
    config = config or OpenDataSciConfig()
    # Like agent messaging, a managed Python environment only makes sense on the user's own machine.
    environment = (
        create_local_environment(deep_learning=is_deep_learning_extra_active())
        if config.runs_locally
        else None
    )
    sandbox_factory = SRTSandboxFactory(environment=environment)
    context_store = LocalContextStore(Path(workspace_path))

    session_id = session_id or uuid.uuid4().hex

    # Skills are loaded in increasing order of precedence: the bundled
    # built-ins, then the workspace's own ``.opendatasci/skills/`` directory,
    # then an explicit ``SKILLS_DIRECTORY`` override. Missing directories are
    # skipped.
    paths: list[Path] = [config.builtin_skills_directory, context_store.root / "skills"]
    if config.skills_directory is not None:
        paths.append(config.skills_directory)
    skill_store = LocalSkillStore(paths)

    checkpointer = MemorySaver()

    # Agents can only reach each other when they share this machine.
    cross_session_manager = (
        LocalCrossSessionCommunicationManager(Path(workspace_path), agent_id=session_id)
        if config.runs_locally
        else None
    )

    return Agent(
        workspace=workspace,
        session_id=session_id,
        sandbox_factory=sandbox_factory,
        skill_store=skill_store,
        context_store=context_store,
        config=config,
        checkpointer=checkpointer,
        cross_session_manager=cross_session_manager,
        environment=environment,
    )
