from __future__ import annotations

from langchain_core.messages import SystemMessage

from opendatasci.configs import OpenDataSciConfig
from opendatasci.prompts.caching import cached_system_prompt
from opendatasci.prompts.prompt_templates import (
    AGENT_MESSAGING_PROMPT,
    COMPUTER_USE_MODE_PROMPT,
    COMPUTER_USE_MODE_SUMMARY,
    EXECUTE_MODE_SUMMARY,
    MAIN_SYSTEM_PROMPT,
    MODES_INTRO,
    NOTEBOOK_MODE_PROMPT,
    NOTEBOOK_MODE_SUMMARY,
    NOTEBOOKS_PROMPT,
    PLAN_MODE_SUMMARY,
    PLAN_MODE_SYSTEM_PROMPT,
    SELF_REVIEW_MODE_SUMMARY,
    SELF_REVIEW_MODE_SYSTEM_PROMPT,
)
from opendatasci.skills.base import Skill, SkillFile


def modes_prompt(*, notebooks: bool = False, computer_use: bool = False) -> str:
    """The "Modes" section of the main prompt: a paragraph on what each mode the
    agent has is for and what it lets the agent do."""
    summaries = [EXECUTE_MODE_SUMMARY, PLAN_MODE_SUMMARY, SELF_REVIEW_MODE_SUMMARY]
    if notebooks:
        summaries.append(NOTEBOOK_MODE_SUMMARY)
    if computer_use:
        summaries.append(COMPUTER_USE_MODE_SUMMARY)
    return "\n\n".join([MODES_INTRO, *summaries])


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
        config: OpenDataSciConfig,
        agent_messaging: bool = False,
        notebooks: bool = False,
        computer_use: bool = False,
    ) -> None:
        self._config = config
        # Guidance for list_agents / message_agent, when the agent has them.
        self._agent_messaging = agent_messaging
        # Guidance for notebook mode, when the agent has notebooks.
        self._notebooks = notebooks
        # Guidance for computer-use mode, when the agent can use the computer.
        self._computer_use = computer_use

    def build(
        self,
        active_skills: list[Skill] | None = None,
        active_skill_files: list[SkillFile] | None = None,
        is_plan_mode: bool = False,
        is_self_review_mode: bool = False,
        is_notebook_mode: bool = False,
        is_computer_use_mode: bool = False,
    ) -> list[SystemMessage]:
        """Build and return the system prompt messages for the current agent state."""

        if is_plan_mode:
            prompt = PLAN_MODE_SYSTEM_PROMPT
        elif is_self_review_mode:
            prompt = SELF_REVIEW_MODE_SYSTEM_PROMPT
        else:
            prompt = MAIN_SYSTEM_PROMPT
            if self._notebooks:
                prompt += NOTEBOOKS_PROMPT + (NOTEBOOK_MODE_PROMPT if is_notebook_mode else "")
            if self._computer_use and is_computer_use_mode:
                prompt += COMPUTER_USE_MODE_PROMPT

        # Stable prefix — carries the cache breakpoint(s). The skill and its
        # file, when loaded, sit immediately after the base prompt in that
        # order so the cached prefix extends through them without
        # invalidation on subsequent turns.
        base_msg = SystemMessage(
            content=cached_system_prompt(
                prompt.format(
                    name=self._config.name,
                    modes=modes_prompt(notebooks=self._notebooks, computer_use=self._computer_use),
                )
                + (AGENT_MESSAGING_PROMPT if self._agent_messaging else ""),
                self._config.provider,
            )  # type: ignore[arg-type]
        )
        return [
            base_msg,
            *skill_system_messages(
                active_skills or [], active_skill_files or [], self._config.provider
            ),
        ]


def skill_system_messages(
    skills: list[Skill], files: list[SkillFile], provider: str
) -> list[SystemMessage]:
    """One cached system message per active skill, then per active skill file."""
    return [
        SystemMessage(content=cached_system_prompt(content, provider))  # type: ignore[arg-type]
        for content in [*(s.content for s in skills), *(f.content for f in files)]
    ]
