from __future__ import annotations

from opendatasci.prompts.prompt_templates import (
    COMPUTER_USE_MODE_SUMMARY,
    NOTEBOOK_MODE_SUMMARY,
    PLAN_MODE_SUMMARY,
    SELF_REVIEW_MODE_SUMMARY,
)
from opendatasci.tools.modes import AgentMode


def test_each_mode_summary_names_the_mode_switch_mode_enters() -> None:
    summaries = {
        AgentMode.PLAN: PLAN_MODE_SUMMARY,
        AgentMode.SELF_REVIEW: SELF_REVIEW_MODE_SUMMARY,
        AgentMode.NOTEBOOK: NOTEBOOK_MODE_SUMMARY,
        AgentMode.COMPUTER_USE: COMPUTER_USE_MODE_SUMMARY,
    }
    assert set(summaries) == set(AgentMode)
    for mode, summary in summaries.items():
        assert f'switch_mode(mode="{mode.value}")' in summary
