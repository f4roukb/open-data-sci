"""Unit tests for opendatasci.prompts.builders (SystemPromptBuilder).

Conversation memory and the current plan are no longer assembled here — they
are recalled by ChatHistoryBuilder and rendered as standalone HumanMessages
(see tests/unit/agents/test_chat_memory.py). These tests cover prompt
selection and provider caching markers.
"""

import pytest
from langchain_core.messages import SystemMessage

from opendatasci.entities.modes import AgentMode
from opendatasci.entities.providers import Provider
from opendatasci.prompts.builders import SystemContextBuilder, modes_prompt
from opendatasci.prompts.prompt_templates import MAIN_SYSTEM_PROMPT, PLAN_MODE_SYSTEM_PROMPT
from opendatasci.tools.modes import DEFAULT_MODES, MODE_SPECS, ModeSpec


def _specs(*extra_modes: AgentMode) -> list[ModeSpec]:
    return [spec for mode, spec in MODE_SPECS.items() if mode in DEFAULT_MODES | {*extra_modes}]


def _build(
    *extra_modes: AgentMode,
    mode: AgentMode = AgentMode.EXECUTION,
    provider: str = "openai",
    agent_messaging: bool = False,
) -> list[SystemMessage]:
    """The prompt of an agent in *mode*, which has *extra_modes* besides the default ones."""
    builder = SystemContextBuilder(
        "Sai", Provider(provider), _specs(*extra_modes), agent_messaging=agent_messaging
    )
    return builder.build(MODE_SPECS[mode])


def _extract_text(content: object) -> str:
    """Flatten a SystemMessage content (str or list of dicts) into a single string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
        return " ".join(parts)
    return str(content)


def _all_text(messages: list[SystemMessage]) -> str:
    return "\n".join(_extract_text(m.content) for m in messages)


class TestSystemPromptBuilderBuild:
    # --- Prompt selection ---

    def test_returns_list_of_system_messages(self) -> None:
        result = _build()
        assert isinstance(result, list)
        assert all(isinstance(m, SystemMessage) for m in result)

    def test_returns_at_least_one_message(self) -> None:
        assert len(_build()) >= 1

    def test_normal_mode_uses_system_prompt(self) -> None:
        assert MAIN_SYSTEM_PROMPT.format(name="Sai", modes=modes_prompt(_specs())) in _all_text(
            _build()
        )

    def test_plan_mode_uses_plan_prompt(self) -> None:
        assert PLAN_MODE_SYSTEM_PROMPT.format(name="Sai") in _all_text(_build(mode=AgentMode.PLAN))

    # --- Provider-specific caching hints ---

    def test_anthropic_provider_adds_cache_control(self) -> None:
        content = _build(provider="anthropic")[0].content
        assert isinstance(content, list)
        assert any("cache_control" in b for b in content if isinstance(b, dict))

    def test_bedrock_provider_adds_cache_point(self) -> None:
        content = _build(provider="bedrock")[0].content
        assert isinstance(content, list)
        assert any("cachePoint" in b for b in content if isinstance(b, dict))

    def test_openai_provider_uses_plain_string(self) -> None:
        content = _build(provider="openai")[0].content
        assert isinstance(content, str)

    def test_gemini_provider_uses_plain_string(self) -> None:
        content = _build(provider="gemini")[0].content
        assert isinstance(content, str)

    def test_ollama_provider_uses_plain_string(self) -> None:
        content = _build(provider="ollama")[0].content
        assert isinstance(content, str)

    def test_openai_compatible_server_provider_uses_plain_string(self) -> None:
        content = _build(provider="openai_compatible_server")[0].content
        assert isinstance(content, str)

    def test_cached_system_prompt_preserves_text(self) -> None:
        # The wrapped content must always carry the full system prompt,
        # regardless of how the provider chooses to mark up cache breakpoints.
        for provider in (
            "anthropic",
            "bedrock",
            "openai",
            "gemini",
            "ollama",
            "openai_compatible_server",
        ):
            text = _all_text(_build(provider=provider))
            assert MAIN_SYSTEM_PROMPT.format(name="Sai", modes=modes_prompt(_specs())) in text, (
                provider
            )

    def test_one_system_message(self) -> None:
        """Loaded skills are messages in the conversation, never part of the system
        prompt: a skill loaded mid-turn leaves the cached prefix unchanged."""
        assert len(_build()) == 1


def _has_cache_marker(content: object) -> bool:
    """Return True if a SystemMessage content carries a provider cache marker.

    Both supported breakpoint shapes are recognised:
    - Anthropic: a ``{"cache_control": {...}}`` field on a text block.
    - Bedrock:   a ``{"cachePoint": {...}}`` standalone block.
    """
    if not isinstance(content, list):
        return False
    for block in content:
        if not isinstance(block, dict):
            continue
        if "cache_control" in block or "cachePoint" in block:
            return True
    return False


class TestSystemPromptCaching:
    @pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
    def test_base_prompt_carries_the_cache_marker(self, provider: str) -> None:
        [message] = _build(provider=provider)
        assert _has_cache_marker(message.content)


class TestSystemPromptBuilderFilesAndOtherAgents:
    def test_file_tools_are_encouraged(self) -> None:
        text = _all_text(_build())
        assert "edit_file" in text
        assert "read_file" in text

    def test_no_agent_messaging_guidance_by_default(self) -> None:
        text = _all_text(_build())
        assert "message_agent" not in text

    def test_agent_messaging_guidance_in_every_mode(self) -> None:
        for mode in AgentMode:
            text = _all_text(_build(mode=mode, agent_messaging=True))
            assert "list_agents" in text
            assert "message_agent" in text

    def test_agent_messaging_guidance_stays_in_the_cached_base_prompt(self) -> None:
        assert len(_build(agent_messaging=True)) == 1


class TestSystemPromptBuilderNotebooks:
    def test_no_notebook_mode_without_notebooks(self) -> None:
        text = _all_text(_build())
        assert "notebook" not in text.lower()

    def test_notebook_mode_is_offered_with_notebooks(self) -> None:
        assert 'switch_mode(mode="notebook")' in _all_text(_build(AgentMode.NOTEBOOK))

    def test_says_where_existing_notebooks_are_to_continue_one(self) -> None:
        text = _all_text(_build(AgentMode.NOTEBOOK))
        assert "opendatasci/notebooks/" in text
        assert "list_notebooks" in text

    def test_notebook_mode_guidance(self) -> None:
        text = _all_text(_build(AgentMode.NOTEBOOK, mode=AgentMode.NOTEBOOK))
        assert "Notebook Mode" in text
        assert "execute_notebook_cell" in text
        assert "exit_notebook_mode" in text
        assert "view_image" in text


class TestSystemPromptBuilderComputerUse:
    def test_no_computer_use_without_a_computer(self) -> None:
        """Cloud agents, which have no computer to use, never hear of it."""
        text = _all_text(_build()).lower()
        for word in ("computer use", "computer_use", "screenshot", "open_file_on_screen"):
            assert word not in text


class TestSystemPromptBuilderModes:
    """The modes overview: a short paragraph on what each mode the agent has is for."""

    @staticmethod
    def _modes(*extra_modes: AgentMode) -> str:
        text = _all_text(_build(*extra_modes))
        return text[text.index("<modes>") : text.index("</modes>")]

    def test_every_mode_the_agent_has(self) -> None:
        modes = self._modes(*AgentMode)
        for entry in (
            "**Execute**",
            'switch_mode(mode="plan")',
            'switch_mode(mode="self_review")',
            'switch_mode(mode="notebook")',
            'switch_mode(mode="computer_use")',
        ):
            assert entry in modes

    def test_only_the_modes_the_agent_has(self) -> None:
        modes = self._modes()
        assert 'mode="notebook"' not in modes
        assert 'mode="computer_use"' not in modes

    def test_says_what_notebook_mode_enables(self) -> None:
        modes = self._modes(AgentMode.NOTEBOOK)
        assert ".ipynb" in modes
        assert "run" in modes

    def test_says_what_computer_use_mode_enables(self) -> None:
        modes = self._modes(AgentMode.COMPUTER_USE)
        assert "screenshot" in modes
        assert "app" in modes

    def test_computer_use_mode_guidance(self) -> None:
        assert "Computer Use Mode" not in _all_text(_build(AgentMode.COMPUTER_USE))
        text = _all_text(_build(AgentMode.COMPUTER_USE, mode=AgentMode.COMPUTER_USE))
        assert "Computer Use Mode" in text
        for tool in (
            "open_file_on_screen",
            "take_screenshot",
            "list_desktop_windows",
            "exit_computer_use_mode",
        ):
            assert tool in text


def test_unreachable_mcp_servers_are_named_after_the_cached_prompt() -> None:
    builder = SystemContextBuilder("Sai", Provider.ANTHROPIC, _specs())
    [prompt] = builder.build(MODE_SPECS[AgentMode.EXECUTION])
    same_prompt, note = builder.build(
        MODE_SPECS[AgentMode.EXECUTION], unreachable_mcp_servers=["crm", "wiki"]
    )
    assert same_prompt == prompt
    assert "crm, wiki" in _extract_text(note.content)
