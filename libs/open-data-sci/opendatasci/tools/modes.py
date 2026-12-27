"""The agent's modes: what each one has, and the tools to enter and leave them.

Adding a mode takes an :class:`~opendatasci.entities.modes.AgentMode` member, its exit tool
(each returns different data: the plan, the review) and its entry in
:data:`MODE_SPECS`. The tools it offers, its prompt and the MCP servers' settings
follow from the entry.
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, override

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, WithJsonSchema, model_validator

from opendatasci.agents.states import AgentState
from opendatasci.entities.modes import AgentMode
from opendatasci.memory.messages import SkillMessage
from opendatasci.memory.plans import Plan
from opendatasci.prompts.prompt_templates import (
    COMPUTER_USE_MODE_PROMPT,
    COMPUTER_USE_MODE_SUMMARY,
    EXECUTE_MODE_SUMMARY,
    MAIN_SYSTEM_PROMPT,
    NOTEBOOK_MODE_PROMPT,
    NOTEBOOK_MODE_SUMMARY,
    NOTEBOOKS_PROMPT,
    PLAN_MODE_SUMMARY,
    PLAN_MODE_SYSTEM_PROMPT,
    SELF_REVIEW_MODE_SUMMARY,
    SELF_REVIEW_MODE_SYSTEM_PROMPT,
)
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tools.base import OpenDataSciBaseTool, ToolOutputQueue
from opendatasci.tools.coding import ExecuteTool
from opendatasci.tools.computer_use import COMPUTER_USE_TOOL_NAMES
from opendatasci.tools.notebooks import NOTEBOOK_TOOL_NAMES
from opendatasci.tools.remote_notebooks import RunRemoteNotebookTool, UploadRemoteNotebookTool
from opendatasci.tools.tasks import TaskTool

DEFAULT_MODES = frozenset({AgentMode.EXECUTION, AgentMode.PLAN, AgentMode.SELF_REVIEW})
"""The modes every agent has. The others need notebooks, or the user's computer."""


_SWITCH_MODE_DESCRIPTION = """\
Switch into {modes}. See the "Modes" section of your system prompt for when to
use each. Only one mode is active at a time: leave it with its exit tool
({exits}) before entering another.

Args:
    mode:          Which mode to enter: {values}.
    summary:       3-4 word status label (e.g. "Planning next steps").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "This task has several interdependent steps — let me plan it first.").
    skill:         Optional skill profile to load before reviewing, only used
                   when mode is "self_review" (e.g. "data-science"). Omit to
                   keep the current skill.\
"""


def _reply(content: str, tool_call_id: str, **update: Any) -> Command[AgentState]:
    """The tool's answer, with what it changes in the agent's state."""
    message = ToolMessage(content=content, tool_call_id=tool_call_id)
    return Command(update={**update, "messages": [message]})


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} or {items[-1]}"


class SwitchModeTool(OpenDataSciBaseTool):
    """Switch into another mode."""

    class CallArgs(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        # Execution mode is entered by leaving another: the model isn't offered it here.
        mode: Annotated[
            AgentMode,
            WithJsonSchema(
                {
                    "type": "string",
                    "enum": [m.value for m in AgentMode if m is not AgentMode.EXECUTION],
                }
            ),
        ]
        summary: str
        communication: str | None = None
        state: Annotated[AgentState, InjectedState]
        tool_call_id: Annotated[str, InjectedToolCallId]
        skill: str | None = None

    TOOL_NAME: ClassVar[str] = "switch_mode"
    name: str = TOOL_NAME
    # Set from the modes the agent has (see _describe_modes).
    description: str = ""
    args_schema: type[BaseModel] = CallArgs

    skill_store: BaseSkillStore
    tool_outputs: ToolOutputQueue
    # The modes the agent has.
    modes: frozenset[AgentMode] = DEFAULT_MODES

    @model_validator(mode="after")
    def _describe_modes(self) -> "SwitchModeTool":
        specs = {
            mode: MODE_SPECS[mode]
            for mode in AgentMode
            if mode in self.modes and mode is not AgentMode.EXECUTION
        }
        self.description = _SWITCH_MODE_DESCRIPTION.format(
            modes=_join([spec.label for spec in specs.values()]),
            exits=", ".join(f"``{spec.exit_tool}``" for spec in specs.values()),
            values=_join([f'"{mode.value}"' for mode in specs]),
        )
        return self

    @override
    async def _arun(
        self,
        mode: AgentMode,
        summary: str,
        state: AgentState,
        tool_call_id: str,
        communication: str | None = None,
        skill: str | None = None,
        **kwargs: Any,
    ) -> Command[AgentState]:
        if state.mode != AgentMode.EXECUTION:
            current = MODE_SPECS[state.mode]
            return _reply(
                f"Cannot switch mode: already in {current.label.lower()}. "
                f"Call {current.exit_tool} first, then {self.TOOL_NAME} again.",
                tool_call_id,
            )
        spec = MODE_SPECS[mode]
        if mode not in self.modes or mode is AgentMode.EXECUTION:
            return _reply(f"{spec.label} is unavailable in this session.", tool_call_id)

        content = spec.on_enter
        update: dict[str, Any] = {"mode": mode}
        if mode is AgentMode.SELF_REVIEW and skill is not None:
            loaded = await self.skill_store.load(skill)
            if loaded is None:
                available = ", ".join(sorted(await self.skill_store.list_skills()))
                return _reply(f"Unknown skill '{skill}'. Available: {available}", tool_call_id)
            update |= {"active_skills": [loaded], "active_skill_files": []}
            await self.tool_outputs.put(SkillMessage.of(loaded))
            content += f" Skill '{skill}' loaded: you see it in the next message."
        return _reply(content, tool_call_id, **update)


class ExitPlanModeTool(OpenDataSciBaseTool):
    """Exit Plan Mode and record the completed plan."""

    class CallArgs(BaseModel):
        final_plan: str
        summary: str
        communication: str | None = None
        tool_call_id: Annotated[str, InjectedToolCallId]

    TOOL_NAME: ClassVar[str] = "exit_plan_mode"
    name: str = TOOL_NAME
    description: str = """\
Exit Plan Mode and record the completed plan.

The plan is persisted and available as context throughout execution. Write each
step as a concise, single-action description; sequence steps so each one's output
feeds naturally into the next.

Args:
    final_plan:    The complete, ordered plan.
    summary:       3-4 word status label (e.g. "Plan ready").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Plan complete — starting execution.").\
"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _arun(
        self,
        final_plan: str,
        summary: str,
        tool_call_id: str,
        communication: str | None = None,
        **kwargs: Any,
    ) -> Command[AgentState]:
        return _reply(
            "Plan recorded and saved. You are back in execution mode. "
            "The plan is now part of your context — work through it step by step.",
            tool_call_id,
            mode=AgentMode.EXECUTION,
            plan=Plan(content=final_plan),
        )


class ExitSelfReviewModeTool(OpenDataSciBaseTool):
    """Exit Self-Review Mode and record the review findings."""

    class CallArgs(BaseModel):
        review: str
        summary: str
        communication: str | None = None
        tool_call_id: Annotated[str, InjectedToolCallId]

    TOOL_NAME: ClassVar[str] = "exit_self_review_mode"
    name: str = TOOL_NAME
    description: str = """\
Exit Self-Review Mode and record the review findings.

Returns to execution mode. If missteps were identified, correct course before proceeding.

# How to use this tool
- Reference concrete results, tool calls, or decisions from the conversation.
- Be specific: name what is wrong (or confirm what is sound) — vague assessments are useless.

Args:
    review:        A clear assessment of whether your work is on the right track.
                   Describe any missteps, incorrect assumptions, or missed steps — or
                   confirm that your progress is sound.
    summary:       3-4 word status label (e.g. "Review complete").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Review done — continuing execution.").\
"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _arun(
        self,
        review: str,
        summary: str,
        tool_call_id: str,
        communication: str | None = None,
        **kwargs: Any,
    ) -> Command[AgentState]:
        content = (
            f"Self-review complete. Review recorded:\n\n{review}\n\n"
            "You are back in execution mode. "
            "If missteps were identified, correct course before proceeding."
        )
        return _reply(content, tool_call_id, mode=AgentMode.EXECUTION)


class ExitNotebookModeTool(OpenDataSciBaseTool):
    """Leave Notebook Mode, back to running commands."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None
        tool_call_id: Annotated[str, InjectedToolCallId]

    TOOL_NAME: ClassVar[str] = "exit_notebook_mode"
    name: str = TOOL_NAME
    description: str = """\
Leave Notebook Mode, back to execution mode and the ``execute`` tool. The
notebooks and their kernels' variables stay, for when you switch back.

Args:
    summary:       3-4 word status label (e.g. "Leaving the notebook").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say.\
"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _arun(
        self, summary: str, tool_call_id: str, communication: str | None = None, **kwargs: Any
    ) -> Command[AgentState]:
        content = "You are back in execution mode: run commands with execute."
        return _reply(content, tool_call_id, mode=AgentMode.EXECUTION)


class ExitComputerUseModeTool(OpenDataSciBaseTool):
    """Leave Computer Use Mode."""

    class CallArgs(BaseModel):
        summary: str
        communication: str | None = None
        tool_call_id: Annotated[str, InjectedToolCallId]

    TOOL_NAME: ClassVar[str] = "exit_computer_use_mode"
    name: str = TOOL_NAME
    description: str = """\
Leave Computer Use Mode, back to execution mode. Apps you opened stay open.

Args:
    summary:       3-4 word status label (e.g. "Done with the desktop").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say.\
"""
    args_schema: type[BaseModel] = CallArgs

    @override
    async def _arun(
        self, summary: str, tool_call_id: str, communication: str | None = None, **kwargs: Any
    ) -> Command[AgentState]:
        content = "You are back in execution mode."
        return _reply(content, tool_call_id, mode=AgentMode.EXECUTION)


@dataclass(frozen=True)
class ModeSpec:
    """One mode."""

    label: str
    # Its paragraph in the "Modes" section of the main prompt.
    summary: str
    # The only way out of it. None for execution, which the others lead back to.
    exit_tool: str | None = None
    # What switch_mode answers on entering it.
    on_enter: str = ""
    # Tools no other mode has.
    own_tools: frozenset[str] = frozenset()
    # Tools it goes without.
    excluded_tools: frozenset[str] = frozenset()
    system_prompt: str = MAIN_SYSTEM_PROMPT
    # Added to the main system prompt, in any mode using it, when the agent has this one.
    main_guidance: str = ""
    # Added to the system prompt while in the mode.
    guidance: str = ""
    # Whether the next turn carries on in it, rather than in execution mode.
    lasts_across_turns: bool = False


# Plan and self-review modes start no work and send nothing out.
_NOT_WHEN_THINKING = frozenset(
    {TaskTool.TOOL_NAME, RunRemoteNotebookTool.TOOL_NAME, UploadRemoteNotebookTool.TOOL_NAME}
)

MODE_SPECS: MappingProxyType[AgentMode, ModeSpec] = MappingProxyType(
    {
        AgentMode.EXECUTION: ModeSpec(label="Execution mode", summary=EXECUTE_MODE_SUMMARY),
        AgentMode.PLAN: ModeSpec(
            label="Plan mode",
            summary=PLAN_MODE_SUMMARY,
            exit_tool=ExitPlanModeTool.TOOL_NAME,
            on_enter=(
                "Plan mode active. Think through the full task carefully and produce a "
                "detailed, ordered plan. Call exit_plan_mode once your plan is complete."
            ),
            excluded_tools=_NOT_WHEN_THINKING,
            system_prompt=PLAN_MODE_SYSTEM_PROMPT,
        ),
        AgentMode.SELF_REVIEW: ModeSpec(
            label="Self-review mode",
            summary=SELF_REVIEW_MODE_SUMMARY,
            exit_tool=ExitSelfReviewModeTool.TOOL_NAME,
            on_enter=(
                "Self-review mode active. Review the entire conversation, all results, "
                "plans, dataset notes, and artefacts produced so far, then assess whether "
                "the analysis is on the right track. "
                "Call exit_self_review_mode once your review is complete."
            ),
            excluded_tools=_NOT_WHEN_THINKING,
            system_prompt=SELF_REVIEW_MODE_SYSTEM_PROMPT,
        ),
        AgentMode.NOTEBOOK: ModeSpec(
            label="Notebook mode",
            summary=NOTEBOOK_MODE_SUMMARY,
            exit_tool=ExitNotebookModeTool.TOOL_NAME,
            on_enter=(
                "Notebook mode active. Work in notebooks: edit_notebook_cell writes cells and "
                "execute_notebook_cell runs them in the notebook's kernel, which keeps variables "
                "between cells. "
                "Call exit_notebook_mode to go back to running commands with execute."
            ),
            own_tools=frozenset(NOTEBOOK_TOOL_NAMES),
            # Code runs in cells, and workers run commands.
            excluded_tools=frozenset({ExecuteTool.TOOL_NAME, TaskTool.TOOL_NAME}),
            main_guidance=NOTEBOOKS_PROMPT,
            guidance=NOTEBOOK_MODE_PROMPT,
            lasts_across_turns=True,
        ),
        AgentMode.COMPUTER_USE: ModeSpec(
            label="Computer use mode",
            summary=COMPUTER_USE_MODE_SUMMARY,
            exit_tool=ExitComputerUseModeTool.TOOL_NAME,
            on_enter=(
                "Computer use mode active. open_file_on_screen opens a workspace file or folder "
                "in an app on the user's screen, and take_screenshot shows you their screen; your "
                "other tools work as usual. Call exit_computer_use_mode when you no longer need "
                "the desktop."
            ),
            own_tools=frozenset(COMPUTER_USE_TOOL_NAMES),
            guidance=COMPUTER_USE_MODE_PROMPT,
            lasts_across_turns=True,
        ),
    }
)

MODE_EXIT_TOOLS = frozenset(spec.exit_tool for spec in MODE_SPECS.values() if spec.exit_tool)


def available_modes(tools: Iterable[BaseTool]) -> frozenset[AgentMode]:
    """The modes an agent with *tools* has: execution, and those it can leave."""
    names = {tool.name for tool in tools}
    return frozenset(
        mode
        for mode, spec in MODE_SPECS.items()
        if spec.exit_tool is None or spec.exit_tool in names
    )


def create_mode_tools(
    skill_store: BaseSkillStore,
    tool_outputs: ToolOutputQueue,
    modes: Collection[AgentMode] = DEFAULT_MODES,
) -> list[BaseTool]:
    """Return the tools to enter and leave *modes*, those the agent has.

    The skill loaded on entering self-review mode comes from *skill_store* and is
    left in *tool_outputs*, for the model's next message.
    """
    exits: list[BaseTool] = [
        ExitSelfReviewModeTool(),
        ExitPlanModeTool(),
        ExitNotebookModeTool(),
        ExitComputerUseModeTool(),
    ]
    offered = {MODE_SPECS[mode].exit_tool for mode in modes}
    return [
        SwitchModeTool(skill_store=skill_store, tool_outputs=tool_outputs, modes=frozenset(modes)),
        *(tool for tool in exits if tool.name in offered),
    ]
