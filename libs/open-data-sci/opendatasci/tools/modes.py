"""Agentic-mode tools: switching into a mode, and exiting it.

Centralises every tool that mutates the ``AgentState.is_*_mode`` flags so the
mode lifecycle lives in one place. Entry is a
single tool (``switch_mode``) that picks the target mode via
:class:`AgentMode`; exit stays mode-specific (``exit_plan_mode`` records the
plan, ``exit_self_review_mode`` records the review) since each returns
different data.
"""

from enum import Enum
from typing import Annotated, Any, ClassVar, override

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.tools.base import InjectedToolCallId
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, model_validator

from opendatasci.agents.states import AgentState
from opendatasci.memory.plans import Plan
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tools.base import OpenDataSciBaseTool


class AgentMode(str, Enum):
    """Modes ``switch_mode`` can enter."""

    PLAN = "plan"
    SELF_REVIEW = "self_review"
    NOTEBOOK = "notebook"
    COMPUTER_USE = "computer_use"


def _active_mode(state: AgentState) -> AgentMode | None:
    if state.is_plan_mode:
        return AgentMode.PLAN
    if state.is_self_review_mode:
        return AgentMode.SELF_REVIEW
    if state.is_notebook_mode:
        return AgentMode.NOTEBOOK
    if state.is_computer_use_mode:
        return AgentMode.COMPUTER_USE
    return None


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

_MODE_NAMES = {
    AgentMode.PLAN: "Plan Mode",
    AgentMode.SELF_REVIEW: "Self-Review Mode",
    AgentMode.NOTEBOOK: "Notebook Mode",
    AgentMode.COMPUTER_USE: "Computer Use Mode",
}


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} or {items[-1]}"


class SwitchModeTool(OpenDataSciBaseTool):
    """Switch into another mode."""

    class CallArgs(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)

        mode: AgentMode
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
    # Whether the agent has notebooks (BaseNotebookManager) to work in.
    notebooks: bool = False
    # Whether the agent can use the user's computer (BaseComputerUseManager).
    computer_use: bool = False

    @model_validator(mode="after")
    def _describe_modes(self) -> "SwitchModeTool":
        modes = [
            mode
            for mode in AgentMode
            if (mode is not AgentMode.NOTEBOOK or self.notebooks)
            and (mode is not AgentMode.COMPUTER_USE or self.computer_use)
        ]
        self.description = _SWITCH_MODE_DESCRIPTION.format(
            modes=_join([_MODE_NAMES[mode] for mode in modes]),
            exits=", ".join(f"``{_exit_tool_name(mode)}``" for mode in modes),
            values=_join([f'"{mode.value}"' for mode in modes]),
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
        current_mode = _active_mode(state)
        if current_mode is not None:
            label = current_mode.value.replace("_", "-")
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=(
                                f"Cannot switch mode: already in {label} mode. "
                                f"Call {_exit_tool_name(current_mode)} first, then "
                                f"{self.TOOL_NAME} again."
                            ),
                            tool_call_id=tool_call_id,
                        )
                    ]
                }
            )

        if mode is AgentMode.PLAN:
            return self._enter_plan_mode(tool_call_id)
        if mode is AgentMode.NOTEBOOK:
            return self._enter_notebook_mode(tool_call_id)
        if mode is AgentMode.COMPUTER_USE:
            return self._enter_computer_use_mode(tool_call_id)
        return await self._enter_self_review_mode(skill, tool_call_id)

    def _enter_plan_mode(self, tool_call_id: str) -> Command[AgentState]:
        return Command(
            update={
                "is_plan_mode": True,
                "messages": [
                    ToolMessage(
                        content=(
                            "Plan Mode active. Think through the full task carefully and produce a "
                            "detailed, ordered plan. Call exit_plan_mode once your plan is complete."
                        ),
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )

    def _enter_notebook_mode(self, tool_call_id: str) -> Command[AgentState]:
        if not self.notebooks:
            content = "Notebook mode is unavailable in this session (no notebooks)."
            return Command(
                update={"messages": [ToolMessage(content=content, tool_call_id=tool_call_id)]}
            )
        content = (
            "Notebook mode active. Work in notebooks: edit_notebook_cell writes cells and "
            "execute_notebook_cell runs them in the notebook's kernel, which keeps variables "
            "between cells. "
            "Call exit_notebook_mode to go back to running commands with execute."
        )
        return Command(
            update={
                "is_notebook_mode": True,
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id)],
            }
        )

    def _enter_computer_use_mode(self, tool_call_id: str) -> Command[AgentState]:
        if not self.computer_use:
            content = "Computer use mode is unavailable in this session (no desktop)."
            return Command(
                update={"messages": [ToolMessage(content=content, tool_call_id=tool_call_id)]}
            )
        content = (
            "Computer use mode active. open_file_on_screen opens a workspace file or folder in "
            "an app on the user's screen, and take_screenshot shows you their screen; your other "
            "tools work as usual. Call exit_computer_use_mode when you no longer need the "
            "desktop."
        )
        return Command(
            update={
                "is_computer_use_mode": True,
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id)],
            }
        )

    async def _enter_self_review_mode(
        self, skill: str | None, tool_call_id: str
    ) -> Command[AgentState]:
        state_update: dict[str, Any] = {"is_self_review_mode": True}
        if skill is not None:
            loaded = await self.skill_store.load(skill)
            if loaded is None:
                available = ", ".join(sorted(await self.skill_store.list_skills()))
                return Command(
                    update={
                        "messages": [
                            ToolMessage(
                                content=f"Unknown skill '{skill}'. Available: {available}",
                                tool_call_id=tool_call_id,
                            )
                        ]
                    }
                )
            state_update["active_skills"] = [loaded]
            state_update["active_skill_files"] = []

        state_update["messages"] = [
            ToolMessage(
                content=(
                    "Self-review mode active. Review the entire conversation, all results, "
                    "plans, dataset notes, and artefacts produced so far, then assess whether "
                    "the analysis is on the right track. "
                    "Call exit_self_review_mode once your review is complete."
                ),
                tool_call_id=tool_call_id,
            )
        ]
        return Command(update=state_update)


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
        return Command(
            update={
                "is_plan_mode": False,
                "plan": Plan(content=final_plan),
                "messages": [
                    ToolMessage(
                        content=(
                            "Plan recorded and saved. You are back in execution mode. "
                            "The plan is now part of your context — work through it step by step."
                        ),
                        tool_call_id=tool_call_id,
                    )
                ],
            }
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
        return Command(
            update={
                "is_self_review_mode": False,
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id)],
            }
        )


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
        return Command(
            update={
                "is_notebook_mode": False,
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id)],
            }
        )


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
        return Command(
            update={
                "is_computer_use_mode": False,
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id)],
            }
        )


def _exit_tool_name(mode: AgentMode) -> str:
    return {
        AgentMode.PLAN: ExitPlanModeTool.TOOL_NAME,
        AgentMode.SELF_REVIEW: ExitSelfReviewModeTool.TOOL_NAME,
        AgentMode.NOTEBOOK: ExitNotebookModeTool.TOOL_NAME,
        AgentMode.COMPUTER_USE: ExitComputerUseModeTool.TOOL_NAME,
    }[mode]


def create_mode_tools(
    skill_store: BaseSkillStore, *, notebooks: bool = False, computer_use: bool = False
) -> list[BaseTool]:
    """Return the mode-switching tools for a session.

    Args:
        skill_store:  Skill store used to resolve the optional ``skill`` argument.
        notebooks:    Whether the agent has notebooks, for notebook mode
                      (``exit_notebook_mode``).
        computer_use: Whether the agent can use the user's computer, for
                      computer-use mode (``exit_computer_use_mode``).
    """
    tools: list[BaseTool] = [
        SwitchModeTool(skill_store=skill_store, notebooks=notebooks, computer_use=computer_use),
        ExitSelfReviewModeTool(),
        ExitPlanModeTool(),
    ]
    if notebooks:
        tools.append(ExitNotebookModeTool())
    if computer_use:
        tools.append(ExitComputerUseModeTool())
    return tools
