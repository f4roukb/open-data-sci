from __future__ import annotations

from opendatasci.entities.modes import AgentMode
from opendatasci.tools.modes import MODE_SPECS


def test_each_mode_summary_names_the_mode_switch_mode_enters() -> None:
    for mode in set(AgentMode) - {AgentMode.EXECUTION}:
        assert f'switch_mode(mode="{mode.value}")' in MODE_SPECS[mode].summary
