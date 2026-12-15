"""Unit tests for opendatasci.tools.modes."""

import pytest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from opendatasci.agents.states import AgentState
from opendatasci.memory.plans import Plan
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tools.modes import (
    AgentMode,
    ExitComputerUseModeTool,
    ExitNotebookModeTool,
    ExitPlanModeTool,
    ExitSelfReviewModeTool,
    SwitchModeTool,
    create_mode_tools,
)

_CALL_ID = "test_call_id"
_STORE = DesktopSkillStore()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _switch_tool() -> SwitchModeTool:
    return SwitchModeTool(skill_store=_STORE)


async def _invoke_switch(
    tool: SwitchModeTool,
    *,
    mode: AgentMode,
    skill: str | None = None,
    is_plan_mode: bool = False,
    is_self_review_mode: bool = False,
) -> Command:
    state = AgentState(is_plan_mode=is_plan_mode, is_self_review_mode=is_self_review_mode)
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
        names = {t.name for t in create_mode_tools(_STORE)}
        assert names == {"switch_mode", "exit_self_review_mode", "exit_plan_mode"}


# ---------------------------------------------------------------------------
# switch_mode – plan
# ---------------------------------------------------------------------------


class TestSwitchToPlanMode:
    @pytest.mark.asyncio
    async def test_sets_is_plan_mode_true_in_state(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        assert result.update.get("is_plan_mode") is True

    @pytest.mark.asyncio
    async def test_returns_command(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        assert isinstance(result, Command)

    @pytest.mark.asyncio
    async def test_response_mentions_plan_mode(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.PLAN)
        assert "Plan Mode" in _message_content(result)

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
            is_self_review_mode=True,
        )
        assert result.update.get("is_plan_mode") is None
        assert "already in self-review mode" in _message_content(result).lower()

    @pytest.mark.asyncio
    async def test_blocked_when_already_in_plan_mode(self) -> None:
        result = await _invoke_switch(
            _switch_tool(),
            mode=AgentMode.PLAN,
            is_plan_mode=True,
        )
        assert "already in plan mode" in _message_content(result).lower()


# ---------------------------------------------------------------------------
# switch_mode – self_review
# ---------------------------------------------------------------------------


class TestSwitchToSelfReviewMode:
    @pytest.mark.asyncio
    async def test_blocked_when_plan_mode_active(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW, is_plan_mode=True)
        assert "already in plan mode" in _message_content(result).lower()

    @pytest.mark.asyncio
    async def test_does_not_set_self_review_when_plan_mode_active(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW, is_plan_mode=True)
        assert "is_self_review_mode" not in result.update

    @pytest.mark.asyncio
    async def test_sets_is_self_review_mode_true_in_state(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW)
        assert result.update.get("is_self_review_mode") is True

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
    async def test_valid_skill_still_enables_self_review_mode(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, skill="data-science"
        )
        assert result.update.get("is_self_review_mode") is True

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
        assert "is_self_review_mode" not in result.update

    @pytest.mark.asyncio
    async def test_command_includes_tool_message_with_correct_id(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.SELF_REVIEW)
        msgs = result.update.get("messages", [])
        assert isinstance(msgs[0], ToolMessage)
        assert msgs[0].tool_call_id == _CALL_ID

    @pytest.mark.asyncio
    async def test_blocked_when_already_in_self_review_mode(self) -> None:
        result = await _invoke_switch(
            _switch_tool(), mode=AgentMode.SELF_REVIEW, is_self_review_mode=True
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
    async def test_sets_is_plan_mode_false_in_state(self) -> None:
        tool = ExitPlanModeTool()
        result = await _invoke_exit_plan(tool)
        assert result.update.get("is_plan_mode") is False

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
    async def test_sets_is_self_review_mode_false_in_state(self) -> None:
        result = await _invoke_exit_self_review(ExitSelfReviewModeTool())
        assert result.update.get("is_self_review_mode") is False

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
        with_notebooks = create_mode_tools(_STORE, notebooks=True)
        assert {t.name for t in with_notebooks} == {
            "switch_mode",
            "exit_self_review_mode",
            "exit_plan_mode",
            "exit_notebook_mode",
        }
        assert "notebook" in with_notebooks[0].description
        assert "notebook" not in create_mode_tools(_STORE)[0].description

    async def test_unavailable_without_notebooks(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.NOTEBOOK)
        assert "is_notebook_mode" not in result.update
        assert "unavailable" in _message_content(result)

    async def test_enter_and_exit(self) -> None:
        switch = SwitchModeTool(skill_store=_STORE, notebooks=True)
        entered = await _invoke_switch(switch, mode=AgentMode.NOTEBOOK)
        assert entered.update["is_notebook_mode"] is True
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
        assert exited.update["is_notebook_mode"] is False
        assert "execute" in _message_content(exited)

    async def test_no_other_mode_from_notebook_mode(self) -> None:
        switch = SwitchModeTool(skill_store=_STORE, notebooks=True)
        state = AgentState(is_notebook_mode=True)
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
        with_computer = create_mode_tools(_STORE, computer_use=True)
        assert "exit_computer_use_mode" in {t.name for t in with_computer}
        assert '"computer_use"' in with_computer[0].description
        without = create_mode_tools(_STORE)
        assert "exit_computer_use_mode" not in {t.name for t in without}
        assert "computer_use" not in without[0].description

    def test_switch_mode_names_every_mode_it_can_enter(self) -> None:
        both = create_mode_tools(_STORE, notebooks=True, computer_use=True)[0].description
        for mode in ('"plan"', '"self_review"', '"notebook"', '"computer_use"'):
            assert mode in both
        assert "exit_notebook_mode" in both
        assert "exit_computer_use_mode" in both

    async def test_unavailable_without_a_computer(self) -> None:
        result = await _invoke_switch(_switch_tool(), mode=AgentMode.COMPUTER_USE)
        assert "is_computer_use_mode" not in result.update
        assert "unavailable" in _message_content(result)

    async def test_enter_and_exit(self) -> None:
        switch = SwitchModeTool(skill_store=_STORE, computer_use=True)
        entered = await _invoke_switch(switch, mode=AgentMode.COMPUTER_USE)
        assert entered.update["is_computer_use_mode"] is True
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
        assert exited.update["is_computer_use_mode"] is False

    async def test_no_other_mode_from_computer_use_mode(self) -> None:
        switch = SwitchModeTool(skill_store=_STORE, notebooks=True, computer_use=True)
        result = await switch.ainvoke(
            {
                "name": switch.name,
                "id": _CALL_ID,
                "args": {
                    "mode": "notebook",
                    "summary": "s",
                    "communication": "c",
                    "state": AgentState(is_computer_use_mode=True),
                },
                "type": "tool_call",
            }
        )
        assert "already in computer-use mode" in _message_content(result)
        assert "exit_computer_use_mode" in _message_content(result)
