"""Agentic-mode tools: switching into Plan/Self-Review mode, and exiting them.

Centralises every tool that mutates ``AgentState.is_plan_mode`` /
``is_self_review_mode`` so the mode lifecycle lives in one place. Entry is a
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


def _active_mode(state: AgentState) -> AgentMode | None:
    if state.is_plan_mode:
        return AgentMode.PLAN
    if state.is_self_review_mode:
        return AgentMode.SELF_REVIEW
    if state.is_notebook_mode:
        return AgentMode.NOTEBOOK
    return None


class SwitchModeTool(OpenDataSciBaseTool):
    """Switch into Plan Mode or Self-Review Mode."""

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
    description: str = """\
Switch into Plan Mode or Self-Review Mode. See the "Modes" section of your \
system prompt for when to use each. Call ``exit_plan_mode`` or \
``exit_self_review_mode`` (whichever matches the mode you entered) to return \
to execution.

Args:
    mode:          Which mode to enter: "plan" or "self_review".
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
    args_schema: type[BaseModel] = CallArgs

    skill_store: BaseSkillStore
    # Whether the agent has notebooks (BaseIPythonNotebookManager) to work in.
    notebooks: bool = False

    @model_validator(mode="after")
    def _describe_notebook_mode(self) -> "SwitchModeTool":
        if self.notebooks:
            self.description = (
                self.description.replace(
                    "Switch into Plan Mode or Self-Review Mode.",
                    "Switch into Plan Mode, Self-Review Mode or Notebook Mode.",
                )
                .replace(
                    'Which mode to enter: "plan" or "self_review".',
                    'Which mode to enter: "plan", "self_review" or "notebook".',
                )
                .replace(
                    "to return to execution.",
                    "to return to execution, or ``exit_notebook_mode`` to leave notebook mode.",
                )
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
            "Notebook mode active. Work in notebooks: edit_cell writes cells and run_cell "
            "runs them in the notebook's kernel, which keeps variables between cells. "
            "Call exit_notebook_mode to go back to running commands with execute."
        )
        return Command(
            update={
                "is_notebook_mode": True,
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


_EXIT_TOOL_NAMES = {
    AgentMode.PLAN: ExitPlanModeTool.TOOL_NAME,
    AgentMode.SELF_REVIEW: ExitSelfReviewModeTool.TOOL_NAME,
    AgentMode.NOTEBOOK: ExitNotebookModeTool.TOOL_NAME,
}


def _exit_tool_name(mode: AgentMode) -> str:
    return _EXIT_TOOL_NAMES[mode]


def create_mode_tools(skill_store: BaseSkillStore, *, notebooks: bool = False) -> list[BaseTool]:
    """Return the mode-switching tools for a session.

    Args:
        skill_store: Skill store used to resolve the optional ``skill`` argument.
        notebooks:   Whether the agent has notebooks, for notebook mode
                     (``exit_notebook_mode``).
    """
    tools: list[BaseTool] = [
        SwitchModeTool(skill_store=skill_store, notebooks=notebooks),
        ExitSelfReviewModeTool(),
        ExitPlanModeTool(),
    ]
    if notebooks:
        tools.append(ExitNotebookModeTool())
    return tools
