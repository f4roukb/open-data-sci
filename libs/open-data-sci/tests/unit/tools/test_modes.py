"""Unit tests for opendatasci.tools.modes."""

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command

from opendatasci.agents.states import AgentState
from opendatasci.entities.modes import AgentMode
from opendatasci.memory.messages import SkillMessage
from opendatasci.memory.plans import Plan
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.modes import (
    DEFAULT_MODES,
    MODE_EXIT_TOOLS,
    MODE_SPECS,
    ExitComputerUseModeTool,
    ExitNotebookModeTool,
    ExitPlanModeTool,
    ExitSelfReviewModeTool,
    SwitchModeTool,
    available_modes,
    create_mode_tools,
)

_CALL_ID = "test_call_id"
_STORE = DesktopSkillStore()
_WITH_NOTEBOOKS = DEFAULT_MODES | {AgentMode.NOTEBOOK}
_WITH_COMPUTER = DEFAULT_MODES | {AgentMode.COMPUTER_USE}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _switch_tool(outputs: ToolOutputQueue | None = None) -> SwitchModeTool:
    return SwitchModeTool(
        skill_store=_STORE,
        tool_outputs=outputs or ToolOutputQueue(),
    )


async def _invoke_switch(
    tool: SwitchModeTool,
    *,
    mode: AgentMode,
    skill: str | None = None,
    current: AgentMode = AgentMode.EXECUTION,
) -> Command:
    state = AgentState(mode=current)
    args: dict = {"mode": mode.value, "summary": "s", "communication": "c", "state": state}
    if skill is not None:
        args["skill"] = skill
    return await tool.ainvoke(
        {"name": tool.name, "id": _CALL_ID, "args": args, "type": "tool_call"}
    )


async def _invoke_exit_plan(tool: ExitPlanModeTool, *, final_plan: str = "plan") -> Command:
    return await tool.ainvoke(
        {
            "name": tool.name,
            "id": _CALL_ID,
            "args": {"final_plan": final_plan, "summary": "s", "communication": "c"},
            "type": "tool_call",
        }
    )


async def _invoke_exit_self_review(
    tool: ExitSelfReviewModeTool, *, review: str = "Looks good."
) -> Command:
    return await tool.ainvoke(
        {
            "name": tool.name,
            "id": _CALL_ID,
            "args": {"review": review, "summary": "s", "communication": "c"},
            "type": "tool_call",
        }
    )


def _message_content(result: Command) -> str:
    msgs = result.update.get("messages", [])
    return msgs[0].content if msgs else ""


# ---------------------------------------------------------------------------
# create_mode_tools – structure
# ---------------------------------------------------------------------------


class TestCreateModeToolsStructure:
    def test_plan_and_self_review_are_always_offered(self) -> None:
        names = {t.name for t in create_mode_tools(_STORE, ToolOutputQueue())}
        assert names == {"switch_mode", "exit_self_review_mode", "exit_plan_mode"}


class TestModeSpecs:
    def test_every_mode_has_a_spec_and_an_exit_tool_of_its_own(self) -> None:
        assert set(MODE_SPECS) == set(AgentMode)
        assert len(MODE_EXIT_TOOLS) == len(AgentMode) - 1
        offered = {t.name for t in create_mode_tools(_STORE, ToolOutputQueue(), AgentMode)}
        assert offered == {"switch_mode", *MODE_EXIT_TOOLS}

    def test_an_agent_has_the_modes_its_tools_can_leave(self) -> None:
        tools = create_mode_tools(_STORE, ToolOutputQueue(), _WITH_NOTEBOOKS)
        assert available_modes(tools) == _WITH_NOTEBOOKS
        assert available_modes([]) == {AgentMode.EXECUTION}

    def test_the_model_is_not_offered_execution_mode_to_enter(self) -> None:
        parameters = convert_to_openai_tool(_switch_tool())["function"]["parameters"]
        assert parameters["properties"]["mode"]["enum"] == [
            "plan",
            "self_review",
            "notebook",
            "computer_use",
        ]


# ---------------------------------------------------------------------------
# switch_mode – plan
# ---------------------------------------------------------------------------


class TestSwitchToPlanMode:
    @pytest.mark.asyncio
    async def test_enters_plan_mode(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        assert result.update["mode"] is AgentMode.PLAN

    @pytest.mark.asyncio
    async def test_returns_command(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        assert isinstance(result, Command)

    @pytest.mark.asyncio
    async def test_response_mentions_plan_mode(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        assert "Plan mode" in _message_content(result)

    @pytest.mark.asyncio
    async def test_response_instructs_to_call_exit(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        assert "exit_plan_mode" in _message_content(result)

    @pytest.mark.asyncio
    async def test_command_includes_tool_message_with_correct_id(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        msgs = result.update.get("messages", [])
        assert isinstance(msgs[0], ToolMessage)
        assert msgs[0].tool_call_id == _CALL_ID

    @pytest.mark.asyncio
    async def test_blocked_when_self_review_mode_active(self) -> None:
        result = await _invoke_switch(
            _switch_tool(),
            mode=AgentMode.PLAN,
            current=AgentMode.SELF_REVIEW,
        )
        assert "mode" not in result.update
        assert "already in self-review mode" in _message_content(result).lower()

    @pytest.mark.asyncio
    async def test_blocked_when_already_in_plan_mode(self) -> None:
        result = await _invoke_switch(
            _switch_tool(),
            mode=AgentMode.PLAN,
            current=AgentMode.PLAN,
        )
        assert "already in plan mode" in _message_content(result).lower()


# ---------------------------------------------------------------------------
# switch_mode – self_review
# ---------------------------------------------------------------------------


class TestSwitchToSelfReviewMode:
    @pytest.mark.asyncio
    async def test_blocked_when_plan_mode_active(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, current=AgentMode.PLAN
        )
        assert "already in plan mode" in _message_content(result).lower()

    @pytest.mark.asyncio
    async def test_does_not_set_self_review_when_plan_mode_active(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, current=AgentMode.PLAN
        )
        assert "mode" not in result.update

    @pytest.mark.asyncio
    async def test_enters_self_review_mode(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW)
        assert result.update["mode"] is AgentMode.SELF_REVIEW

    @pytest.mark.asyncio
    async def test_response_mentions_self_review_mode(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW)
        assert "self-review" in _message_content(result).lower()

    @pytest.mark.asyncio
    async def test_response_instructs_to_call_exit(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW)
        assert "exit_self_review_mode" in _message_content(result)

    @pytest.mark.asyncio
    async def test_no_skill_does_not_update_active_skills(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW)
        assert "active_skills" not in result.update

    @pytest.mark.asyncio
    async def test_valid_skill_sets_active_skills(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, skill="data-science"
        )
        skills = result.update.get("active_skills", [])
        assert len(skills) == 1
        assert skills[0].name == "data-science"

    @pytest.mark.asyncio
    async def test_valid_skill_reaches_the_conversation(self) -> None:
        outputs = ToolOutputQueue()
        result = await _invoke_switch(
            _switch_tool(outputs), mode=AgentMode.SELF_REVIEW, skill="data-science"
        )
        [message] = await outputs.pull()
        assert isinstance(message, SkillMessage)
        assert message.skill == "data-science"
        assert "next message" in _message_content(result)

    @pytest.mark.asyncio
    async def test_valid_skill_still_enables_self_review_mode(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, skill="data-science"
        )
        assert result.update["mode"] is AgentMode.SELF_REVIEW

    @pytest.mark.asyncio
    async def test_unknown_skill_returns_error(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, skill="nonexistent_skill"
        )
        assert "unknown skill" in _message_content(result).lower()

    @pytest.mark.asyncio
    async def test_unknown_skill_does_not_enable_self_review_mode(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, skill="nonexistent_skill"
        )
        assert "mode" not in result.update

    @pytest.mark.asyncio
    async def test_command_includes_tool_message_with_correct_id(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW)
        msgs = result.update.get("messages", [])
        assert isinstance(msgs[0], ToolMessage)
        assert msgs[0].tool_call_id == _CALL_ID

    @pytest.mark.asyncio
    async def test_blocked_when_already_in_self_review_mode(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, current=AgentMode.SELF_REVIEW
        )
        assert "already in self-review mode" in _message_content(result).lower()


# ---------------------------------------------------------------------------
# exit_plan_mode
# ---------------------------------------------------------------------------


class TestExitPlanMode:
    @pytest.mark.asyncio
    async def test_records_the_plan_in_the_conversation(self) -> None:
        result = await _invoke_exit_plan(ExitPlanModeTool(), final_plan="Step 1: do X")
        plan = result.update["plan"]
        assert isinstance(plan, Plan)
        assert plan.content == "Step 1: do X"
        assert plan.created_at.tzinfo is not None

    @pytest.mark.asyncio
    async def test_returns_to_execution_mode(self) -> None:
        tool = ExitPlanModeTool()
        result = await _invoke_exit_plan(tool)
        assert result.update["mode"] is AgentMode.EXECUTION

    @pytest.mark.asyncio
    async def test_returns_command(self) -> None:
        tool = ExitPlanModeTool()
        result = await _invoke_exit_plan(tool)
        assert isinstance(result, Command)

    @pytest.mark.asyncio
    async def test_response_confirms_plan_recorded(self) -> None:
        tool = ExitPlanModeTool()
        content = _message_content(await _invoke_exit_plan(tool))
        assert "recorded" in content.lower() or "saved" in content.lower()

    @pytest.mark.asyncio
    async def test_response_mentions_execution_mode(self) -> None:
        tool = ExitPlanModeTool()
        assert "execution mode" in _message_content(await _invoke_exit_plan(tool)).lower()

    @pytest.mark.asyncio
    async def test_command_includes_tool_message_with_correct_id(self) -> None:
        tool = ExitPlanModeTool()
        msgs = (await _invoke_exit_plan(tool)).update.get("messages", [])
        assert isinstance(msgs[0], ToolMessage)
        assert msgs[0].tool_call_id == _CALL_ID


# ---------------------------------------------------------------------------
# exit_self_review_mode
# ---------------------------------------------------------------------------


class TestExitSelfReviewMode:
    @pytest.mark.asyncio
    async def test_returns_to_execution_mode(self) -> None:
        result = await _invoke_exit_self_review(ExitSelfReviewModeTool())
        assert result.update["mode"] is AgentMode.EXECUTION

    @pytest.mark.asyncio
    async def test_response_contains_review_text(self) -> None:
        result = await _invoke_exit_self_review(
            ExitSelfReviewModeTool(), review="Analysis is on track."
        )
        assert "Analysis is on track." in _message_content(result)

    @pytest.mark.asyncio
    async def test_response_mentions_execution_mode(self) -> None:
        result = await _invoke_exit_self_review(ExitSelfReviewModeTool(), review="Done.")
        assert "execution mode" in _message_content(result).lower()

    @pytest.mark.asyncio
    async def test_command_includes_tool_message_with_correct_id(self) -> None:
        msgs = (await _invoke_exit_self_review(ExitSelfReviewModeTool())).update.get("messages", [])
        assert isinstance(msgs[0], ToolMessage)
        assert msgs[0].tool_call_id == _CALL_ID


# ---------------------------------------------------------------------------
# notebook mode
# ---------------------------------------------------------------------------


class TestNotebookMode:
    def test_offered_only_with_notebooks(self) -> None:
        with_notebooks = create_mode_tools(_STORE, ToolOutputQueue(), modes=_WITH_NOTEBOOKS)
        assert {t.name for t in with_notebooks} == {
            "switch_mode",
            "exit_self_review_mode",
            "exit_plan_mode",
            "exit_notebook_mode",
        }
        assert '"notebook"' in with_notebooks[0].description
        assert "notebook" not in create_mode_tools(_STORE, ToolOutputQueue())[0].description

    async def test_unavailable_without_notebooks(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.NOTEBOOK)
        assert "mode" not in result.update
        assert "unavailable" in _message_content(result)

    async def test_enter_and_exit(self) -> None:
        switch = SwitchModeTool(
            skill_store=_STORE, tool_outputs=ToolOutputQueue(), modes=_WITH_NOTEBOOKS
        )
        entered = await _invoke_switch(switch, mode=AgentMode.NOTEBOOK)
        assert entered.update["mode"] is AgentMode.NOTEBOOK
        assert "exit_notebook_mode" in _message_content(entered)

        exit_tool = ExitNotebookModeTool()
        exited = await exit_tool.ainvoke(
            {
                "name": exit_tool.name,
                "id": _CALL_ID,
                "args": {"summary": "s", "communication": "c"},
                "type": "tool_call",
            }
        )
        assert exited.update["mode"] is AgentMode.EXECUTION
        assert "execute" in _message_content(exited)

    async def test_no_other_mode_from_notebook_mode(self) -> None:
        switch = SwitchModeTool(
            skill_store=_STORE, tool_outputs=ToolOutputQueue(), modes=_WITH_NOTEBOOKS
        )
        state = AgentState(mode=AgentMode.NOTEBOOK)
        result = await switch.ainvoke(
            {
                "name": switch.name,
                "id": _CALL_ID,
                "args": {"mode": "plan", "summary": "s", "communication": "c", "state": state},
                "type": "tool_call",
            }
        )
        assert "already in notebook mode" in _message_content(result)
        assert "exit_notebook_mode" in _message_content(result)


# ---------------------------------------------------------------------------
# computer-use mode
# ---------------------------------------------------------------------------


class TestComputerUseMode:
    def test_offered_only_with_a_computer(self) -> None:
        with_computer = create_mode_tools(_STORE, ToolOutputQueue(), modes=_WITH_COMPUTER)
        assert "exit_computer_use_mode" in {t.name for t in with_computer}
        assert '"computer_use"' in with_computer[0].description
        without = create_mode_tools(_STORE, ToolOutputQueue())
        assert "exit_computer_use_mode" not in {t.name for t in without}
        assert "computer_use" not in without[0].description

    def test_switch_mode_names_every_mode_it_can_enter(self) -> None:
        both = create_mode_tools(_STORE, ToolOutputQueue(), modes=frozenset(AgentMode))[
            0
        ].description
        for mode in ('"plan"', '"self_review"', '"notebook"', '"computer_use"'):
            assert mode in both
        assert "exit_notebook_mode" in both
        assert "exit_computer_use_mode" in both

    async def test_unavailable_without_a_computer(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.COMPUTER_USE)
        assert "mode" not in result.update
        assert "unavailable" in _message_content(result)

    async def test_enter_and_exit(self) -> None:
        switch = SwitchModeTool(
            skill_store=_STORE, tool_outputs=ToolOutputQueue(), modes=_WITH_COMPUTER
        )
        entered = await _invoke_switch(switch, mode=AgentMode.COMPUTER_USE)
        assert entered.update["mode"] is AgentMode.COMPUTER_USE
        for tool in ("open_file_on_screen", "take_screenshot", "exit_computer_use_mode"):
            assert tool in _message_content(entered)

        exit_tool = ExitComputerUseModeTool()
        exited = await exit_tool.ainvoke(
            {
                "name": exit_tool.name,
                "id": _CALL_ID,
                "args": {"summary": "s", "communication": "c"},
                "type": "tool_call",
            }
        )
        assert exited.update["mode"] is AgentMode.EXECUTION

    async def test_no_other_mode_from_computer_use_mode(self) -> None:
        switch = SwitchModeTool(
            skill_store=_STORE, tool_outputs=ToolOutputQueue(), modes=frozenset(AgentMode)
        )
        result = await switch.ainvoke(
            {
                "name": switch.name,
                "id": _CALL_ID,
                "args": {
                    "mode": "notebook",
                    "summary": "s",
                    "communication": "c",
                    "state": AgentState(mode=AgentMode.COMPUTER_USE),
                },
                "type": "tool_call",
            }
        )
        assert "already in computer use mode" in _message_content(result)
        assert "exit_computer_use_mode" in _message_content(result)
