"""
OpenDataSci — AI-powered data analytics SDK.

Quick start::

    from opendatasci import Invocation, OpenDataSciConfig, create_desktop_agent

    async with create_desktop_agent("/data/sales.csv") as agent:
        invocation = Invocation.from_text("What is the average revenue by region?")
        async for event in agent.astream(invocation):
            print(event)

Package layout::

    opendatasci/
        configs.py      OpenDataSciConfig — all settings in one place
        aws_credentials.py  a tenant's AWS credentials, as a boto3 session
        agents/         agent orchestration: graph, state, interrupts, workers
        api/            serving agents over A2A
        communication/  messaging between agents in the same workspace
        computer_use/   opening files in the user's apps, and screenshots of their screen
        context/        dataset context stores
        entities/       plain data types shared across the package
        human_inputs/   asking the user to approve actions
        integrations/   where the agent finds its MCP servers
        memory/         chat history, its summaries and the plan
        models/         LLM provider factory and per-provider adapters
        notebooks/      the notebooks the agent writes and runs, and their kernels
        prompts/        system prompt templates and builders
        python_env/     the desktop's managed Python environment
        sandbox/        sandbox abstraction and its SRT, IPython and AgentCore implementations
        skills/         skill loading and registry
        streaming/      AgentStreamEvent types and stream processors
        tasks/          background task tracking (BackgroundTaskManagerBase and its implementations)
        tools/          LangChain tools available to the agent
        workspace/      BaseWorkspace ABC and its desktop and S3 implementations
"""

from typing import TYPE_CHECKING, Any

from opendatasci._utils.package_extras_utils import install_command
from opendatasci._utils.version import package_version
from opendatasci.agents.agents import Agent, Invocation
from opendatasci.configs import OpenDataSciConfig
from opendatasci.memory.chat_memory import ChatTurnContext
from opendatasci.sandbox.base import SandboxExecResult
from opendatasci.streaming.events import AgentStreamEvent

if TYPE_CHECKING:
    from opendatasci.agents.agents_factory import create_desktop_agent
    from opendatasci.workspace.desktop import DesktopWorkspace

__version__ = package_version()

# Desktop names load on first use, so a service that wires its own
# implementations never loads the desktop ones.
_DESKTOP_NAMES = {
    "create_desktop_agent": "opendatasci.agents.agents_factory",
    "DesktopWorkspace": "opendatasci.workspace.desktop",
}


def __getattr__(name: str) -> Any:
    if name in _DESKTOP_NAMES:
        import importlib

        try:
            return getattr(importlib.import_module(_DESKTOP_NAMES[name]), name)
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"{name} needs {exc.name!r}. Run: {install_command('desktop')}"
            ) from exc
    raise AttributeError(f"module 'opendatasci' has no attribute {name!r}")


__all__ = [
    "Agent",
    "Invocation",
    "create_desktop_agent",
    "ChatTurnContext",
    "OpenDataSciConfig",
    "SandboxExecResult",
    "AgentStreamEvent",
    "DesktopWorkspace",
]
