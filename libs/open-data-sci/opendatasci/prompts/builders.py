from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from langchain_core.messages import SystemMessage

from opendatasci.entities.providers import Provider
from opendatasci.prompts.caching import cached_system_prompt
from opendatasci.prompts.prompt_templates import (
    AGENT_MESSAGING_PROMPT,
    MAIN_SYSTEM_PROMPT,
    MODES_INTRO,
    UNREACHABLE_MCP_SERVERS_PROMPT,
)

if TYPE_CHECKING:  # the tools import the prompts
    from opendatasci.tools.modes import ModeSpec


def modes_prompt(modes: Iterable[ModeSpec]) -> str:
    """The "Modes" section of the main prompt: a paragraph on what each of *modes*,
    those the agent has, is for and what it lets the agent do."""
    return "\n\n".join([MODES_INTRO, *(mode.summary for mode in modes)])


class SystemContextBuilder:
    """Assembles the system prompt for each conversation turn.

    Emits system messages in this order, each carrying its own cache
    breakpoint so the cached prefix extends as far as possible without
    invalidation on subsequent turns:

    1. Base prompt (main, plan, or self-review depending on mode) — cached.
    2. The active skill's ``SKILL.md``, if one is loaded — cached.
    3. The active file bundled with that skill, if one is loaded — cached.
    """

    def __init__(
        self,
        name: str,
        provider: Provider,
        modes: list[ModeSpec],
        agent_messaging: bool = False,
    ) -> None:
        self._name = name
        self._provider = provider
        # Guidance for list_agents / message_agent, when the agent has them.
        self._agent_messaging = agent_messaging
        # The modes the agent has.
        self._modes = modes

    def build(
        self, mode: ModeSpec, unreachable_mcp_servers: Sequence[str] = ()
    ) -> list[SystemMessage]:
        """Build and return the system prompt messages for an agent in *mode*,
        with a note about the MCP servers it can't reach, if any."""
        prompt = mode.system_prompt
        if prompt is MAIN_SYSTEM_PROMPT:
            prompt += "".join(available.main_guidance for available in self._modes)
        prompt += mode.guidance

        # Stable prefix — carries the cache breakpoint. Loaded skills are not
        # part of it: they are messages in the conversation (SkillMessage), so
        # loading one leaves this prefix, and the provider's cache of it, intact.
        base_msg = SystemMessage(
            content=cached_system_prompt(
                prompt.format(
                    name=self._name,
                    modes=modes_prompt(self._modes),
                )
                + (AGENT_MESSAGING_PROMPT if self._agent_messaging else ""),
                self._provider,
            )  # type: ignore[arg-type]
        )
        if not unreachable_mcp_servers:
            return [base_msg]
        # A message of its own, so that the prefix above stays cached.
        note = UNREACHABLE_MCP_SERVERS_PROMPT.format(servers=", ".join(unreachable_mcp_servers))
        return [base_msg, SystemMessage(content=note)]
