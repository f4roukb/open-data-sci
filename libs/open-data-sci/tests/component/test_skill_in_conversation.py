"""A skill the agent loads mid-turn: a real agent and a scripted LLM, recording
what the model is sent at every step."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from opendatasci.agents.agents import Agent, Invocation
from opendatasci.context.desktop import DesktopContextStore
from opendatasci.memory.messages import SkillMessage
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.skills import create_skill_tools
from opendatasci.workspace.desktop import DesktopWorkspace
from tests.component.conftest import _ScriptedChatModel, _StubSandboxFactory


class _RecordingChatModel(_ScriptedChatModel):
    """Scripted, and keeps the messages of every call."""

    calls: list[list[BaseMessage]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # type: ignore[override]
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


_LOAD = AIMessage(
    content="",
    tool_calls=[
        {
            "name": "load_skill",
            "args": {"skill_name": "alpha", "summary": "Loading alpha"},
            "id": "call-1",
        }
    ],
)


async def test_a_skill_loaded_mid_turn_follows_its_step_and_keeps_the_system_prompt(
    tmp_path: Path, mock_sandbox: object
) -> None:
    skills = tmp_path / "skills" / "alpha"
    skills.mkdir(parents=True)
    (skills / "SKILL.md").write_text("---\nname: alpha\ndescription: d\n---\nalpha body\n")
    workspace = tmp_path / "data"
    workspace.mkdir()
    store = DesktopSkillStore([tmp_path / "skills"])
    outputs = ToolOutputQueue()
    llm = _RecordingChatModel(messages=iter([_LOAD, AIMessage(content="done")]), calls=[])
    with (
        patch("opendatasci.agents.agents.create_model", return_value=llm),
        patch("opendatasci.agents.agents.create_secondary_model", return_value=None),
        patch("opendatasci.agents.agents.with_retry", side_effect=lambda x: x),
    ):
        agent = Agent(
            workspace=DesktopWorkspace(workspace),
            session_id="s",
            tenant_id="me",
            context_store=DesktopContextStore(workspace),
            skill_store=store,
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
            sandbox_factory=_StubSandboxFactory(mock_sandbox),  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            tools=create_skill_tools(store, outputs),
            tool_outputs=outputs,
        )
        async with agent:
            events: list[Any] = [e async for e in agent.astream(Invocation.from_text("go"))]
    assert events

    first, second = llm.calls
    system = [m for m in first if isinstance(m, SystemMessage)]
    assert [m for m in second if isinstance(m, SystemMessage)] == system
    assert second[: len(first)] == first  # the prompt only grew
    assert isinstance(second[-2], ToolMessage)
    assert isinstance(second[-1], SkillMessage)
    assert "alpha body" in str(second[-1].content)
