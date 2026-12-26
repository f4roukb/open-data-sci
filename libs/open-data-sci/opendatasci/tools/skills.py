"""Skills tools: load_skill and list_skills.

Skills follow the open Agent Skills format: a skill is a ``SKILL.md`` with a
name, a description of when to use it, and Markdown instructions, plus files
bundled with it (e.g. ``references/*.md``) that the instructions point to.

``list_skills`` surfaces each skill's name and description; ``load_skill``
loads a skill and/or one of its files: the model gets it as the message after
the step, not in the system prompt, which stays the same so providers keep it
cached.
"""

import json
from typing import Annotated, Any, ClassVar, override

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict

from opendatasci.agents.states import AgentState
from opendatasci.memory.messages import SkillMessage
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tools.base import OpenDataSciBaseTool, ToolOutputQueue


def _reply(tool_call_id: str, content: str, **update: object) -> Command[AgentState]:
    message = ToolMessage(content=content, tool_call_id=tool_call_id)
    return Command(update={**update, "messages": [message]})


class LoadSkillTool(OpenDataSciBaseTool):
    """Load a skill and/or a file bundled with it to inform your work."""

    class CallArgs(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        summary: str
        communication: str | None = None
        state: Annotated[AgentState, InjectedState]
        tool_call_id: Annotated[str, InjectedToolCallId]
        skill_name: str | None = None
        file: str | None = None

    TOOL_NAME: ClassVar[str] = "load_skill"
    name: str = TOOL_NAME
    description: str = """\
Load a skill and/or a file bundled with it to inform your work.

A skill's instructions often point to files bundled with it (e.g.
``references/validation.md``) that hold the detailed know-how for one
part of the work — load the one you need via ``file``.

Call ``list_skills`` first if you are not sure what is available. The
skill or file appears in the message after this call. One skill and one
of its files are active at a time: loading a skill replaces the current
one (and clears its loaded file); loading a file replaces the current
file. One replaced stays in the conversation, but no longer applies.

# When to use this tool
- At the start of a domain-specific task: load the skill for that
  task, then the file it points you to for the step at hand.
- When moving to another step of the same task: load the next file.
- When switching task domains mid-session.

Args:
    skill_name:    Name of the skill to load (e.g. ``"data-science"``).
                   Omit to load a file of the currently loaded skill.
    file:          Path of a file bundled with the skill, relative to the
                   skill (e.g. ``"references/exploratory_analysis.md"``).
    summary:       3-4 word status label (e.g. "Loading data science skill").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me load the data science skill for this task.").\
"""
    args_schema: type[BaseModel] = CallArgs

    skill_store: BaseSkillStore
    tool_outputs: ToolOutputQueue

    @override
    async def _arun(
        self,
        summary: str,
        state: AgentState,
        tool_call_id: str,
        communication: str | None = None,
        skill_name: str | None = None,
        file: str | None = None,
        **kwargs: Any,
    ) -> Command[AgentState]:
        active = state.active_skills[0] if state.active_skills else None
        target = skill_name or (active.name if active is not None else None)
        if target is None:
            return _reply(
                tool_call_id,
                "Provide `skill_name` (no skill is loaded yet). "
                "Call `list_skills` to see what is available.",
            )

        update: dict[str, object] = {}
        confirmations: list[str] = []
        loaded_messages: list[SkillMessage] = []
        if active is not None and active.name == target:
            if file is None:
                confirmations.append(f"Skill '{target}' is already loaded.")
        else:
            skill = await self.skill_store.load(target)
            if skill is None:
                available = ", ".join(sorted(await self.skill_store.list_skills())) or "(none)"
                return _reply(
                    tool_call_id, f"Unknown skill '{target}'. Available skills: {available}"
                )
            update["active_skills"] = [skill]
            update["active_skill_files"] = []
            loaded_messages.append(SkillMessage.of(skill))
            confirmations.append(f"Skill '{target}' loaded.")

        if file is not None:
            current = state.active_skill_files[0] if state.active_skill_files else None
            if not update and current is not None and current.path == file:
                confirmations.append(f"File '{file}' is already loaded.")
            else:
                loaded = await self.skill_store.load_file(target, file)
                if loaded is None:
                    return _reply(
                        tool_call_id,
                        f"File '{file}' not found in skill '{target}'. Use a path the "
                        "skill's instructions point to, relative to the skill.",
                    )
                update["active_skill_files"] = [loaded]
                loaded_messages.append(SkillMessage.of(loaded))
                confirmations.append(f"Loaded '{file}' from skill '{target}'.")

        for message in loaded_messages:
            await self.tool_outputs.put(message)
        if loaded_messages:
            confirmations.append("You see it in the next message.")
        return _reply(tool_call_id, " ".join(confirmations), **update)


class ListSkillsTool(OpenDataSciBaseTool):
    """List the skills available to load, with what each is for."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "list_skills"
    name: str = TOOL_NAME
    description: str = """\
List the skills available to load, each with a description of what it
covers and when to use it. Load one via ``load_skill(skill_name=...)``.

Returns a JSON object with ``skills``: a list of ``{name, description}``.

Args:
    summary:       3-4 word status label (e.g. "Checking available skills").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me check what skills are available.").\
"""
    args_schema: type[BaseModel] = CallArgs

    skill_store: BaseSkillStore

    @override
    async def _arun(self, summary: str, communication: str | None = None, **kwargs: Any) -> str:
        skills = await self.skill_store.list_skills()
        return json.dumps(
            {
                "skills": [
                    {"name": name, "description": skills[name].description}
                    for name in sorted(skills)
                ]
            }
        )


def create_skill_tools(
    skill_store: BaseSkillStore, tool_outputs: ToolOutputQueue
) -> list[BaseTool]:
    """Return the ``load_skill`` and ``list_skills`` tools bound to *skill_store*.

    ``load_skill`` leaves what it loads in *tool_outputs*, for the model's next message.
    """
    return [
        LoadSkillTool(skill_store=skill_store, tool_outputs=tool_outputs),
        ListSkillsTool(skill_store=skill_store),
    ]
