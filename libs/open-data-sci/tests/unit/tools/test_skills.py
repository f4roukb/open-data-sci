"""Unit tests for opendatasci.tools.skills (list_skills / load_skill)."""

import json
from pathlib import Path

import pytest
from langgraph.types import Command

from opendatasci.agents.states import AgentState
from opendatasci.memory.messages import SkillMessage
from opendatasci.skills import Skill, SkillFile
from opendatasci.skills.base import BaseSkillStore
from opendatasci.skills.desktop import DesktopSkillStore
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.skills import create_skill_tools

_CALL_ID = "test_call_id"


@pytest.fixture
def store(tmp_path: Path) -> BaseSkillStore:
    """Two skills: ``alpha`` (with a reference file) and ``beta``."""
    for name in ("alpha", "beta"):
        skill_dir = tmp_path / name
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Use {name} for {name} work.\n---\n{name} body\n"
        )
    (tmp_path / "alpha" / "references").mkdir()
    (tmp_path / "alpha" / "references" / "deep.md").write_text("alpha deep dive")
    return DesktopSkillStore([tmp_path])


async def _load(
    store: BaseSkillStore,
    *,
    state: AgentState | None = None,
    outputs: ToolOutputQueue | None = None,
    **args: str,
) -> Command:
    tool = create_skill_tools(store, outputs or ToolOutputQueue())[0]
    call_args = {"summary": "s", "communication": "c", **args}
    call_args["state"] = state if state is not None else AgentState()
    return await tool.ainvoke(
        {"name": tool.name, "id": _CALL_ID, "args": call_args, "type": "tool_call"}
    )


async def _delivered(store: BaseSkillStore, **kwargs: object) -> list[SkillMessage]:
    """What load_skill leaves for the model, delivered after its step."""
    outputs = ToolOutputQueue()
    await _load(store, outputs=outputs, **kwargs)  # type: ignore[arg-type]
    messages = await outputs.pull()
    assert all(isinstance(m, SkillMessage) for m in messages)
    return messages  # type: ignore[return-value]


def _text(result: Command) -> str:
    return result.update["messages"][0].content


class TestCreateSkillTools:
    def test_returns_load_and_list_tools(self, store: BaseSkillStore) -> None:
        assert [t.name for t in create_skill_tools(store, ToolOutputQueue())] == [
            "load_skill",
            "list_skills",
        ]


class TestListSkillsTool:
    async def test_lists_names_with_descriptions(self, store: BaseSkillStore) -> None:
        tool = create_skill_tools(store, ToolOutputQueue())[1]
        payload = json.loads(await tool.ainvoke({"summary": "s", "communication": "c"}))
        assert payload == {
            "skills": [
                {"name": "alpha", "description": "Use alpha for alpha work."},
                {"name": "beta", "description": "Use beta for beta work."},
            ]
        }

    async def test_builtin_catalog_is_listed(self) -> None:
        tool = create_skill_tools(DesktopSkillStore(), ToolOutputQueue())[1]
        payload = json.loads(await tool.ainvoke({"summary": "s", "communication": "c"}))
        names = {entry["name"] for entry in payload["skills"]}
        assert {"data-science", "machine-learning", "kaggle-com"} <= names
        assert all(entry["description"] for entry in payload["skills"])


class TestLoadSkill:
    async def test_no_args_is_an_error(self, store: BaseSkillStore) -> None:
        result = await _load(store)
        assert "skill_name" in _text(result)
        assert set(result.update) == {"messages"}

    async def test_loads_skill_into_state(self, store: BaseSkillStore) -> None:
        result = await _load(store, skill_name="alpha")
        assert result.update["active_skills"] == [
            Skill(name="alpha", description="Use alpha for alpha work.", content="alpha body\n")
        ]
        assert result.update["active_skill_files"] == []
        assert "Skill 'alpha' loaded." in _text(result)

    async def test_tool_message_carries_call_id(self, store: BaseSkillStore) -> None:
        result = await _load(store, skill_name="alpha")
        assert result.update["messages"][0].tool_call_id == _CALL_ID

    async def test_unknown_skill_is_an_error_listing_available(self, store: BaseSkillStore) -> None:
        result = await _load(store, skill_name="gamma")
        assert "Unknown skill 'gamma'" in _text(result)
        assert "alpha, beta" in _text(result)
        assert set(result.update) == {"messages"}

    async def test_already_loaded_skill_is_not_reloaded(self, store: BaseSkillStore) -> None:
        state = AgentState(active_skills=[Skill(name="alpha", content="x")])
        result = await _load(store, state=state, skill_name="alpha")
        assert "already loaded" in _text(result)
        assert "active_skills" not in result.update

    async def test_switching_skill_replaces_it_and_clears_its_file(
        self, store: BaseSkillStore
    ) -> None:
        state = AgentState(
            active_skills=[Skill(name="alpha", content="x")],
            active_skill_files=[SkillFile(skill="alpha", path="references/deep.md", content="y")],
        )
        result = await _load(store, state=state, skill_name="beta")
        assert [s.name for s in result.update["active_skills"]] == ["beta"]
        assert result.update["active_skill_files"] == []

    async def test_loads_skill_and_file_together(self, store: BaseSkillStore) -> None:
        result = await _load(store, skill_name="alpha", file="references/deep.md")
        assert [s.name for s in result.update["active_skills"]] == ["alpha"]
        assert result.update["active_skill_files"] == [
            SkillFile(skill="alpha", path="references/deep.md", content="alpha deep dive")
        ]
        assert "references/deep.md" in _text(result)

    async def test_file_alone_uses_the_active_skill(self, store: BaseSkillStore) -> None:
        state = AgentState(active_skills=[Skill(name="alpha", content="x")])
        result = await _load(store, state=state, file="references/deep.md")
        assert "active_skills" not in result.update
        assert result.update["active_skill_files"][0].content == "alpha deep dive"

    async def test_file_without_any_skill_is_an_error(self, store: BaseSkillStore) -> None:
        result = await _load(store, file="references/deep.md")
        assert "skill_name" in _text(result)
        assert set(result.update) == {"messages"}

    async def test_missing_file_is_an_error_and_changes_nothing(
        self, store: BaseSkillStore
    ) -> None:
        result = await _load(store, skill_name="alpha", file="references/nope.md")
        assert "references/nope.md" in _text(result)
        assert set(result.update) == {"messages"}

    async def test_already_loaded_file_is_not_reloaded(self, store: BaseSkillStore) -> None:
        state = AgentState(
            active_skills=[Skill(name="alpha", content="x")],
            active_skill_files=[SkillFile(skill="alpha", path="references/deep.md", content="y")],
        )
        result = await _load(store, state=state, file="references/deep.md")
        assert "already loaded" in _text(result)
        assert "active_skill_files" not in result.update

    async def test_builtin_skill_and_reference_load(self) -> None:
        result = await _load(
            DesktopSkillStore(), skill_name="kaggle-com", file="references/competitions.md"
        )
        assert result.update["active_skills"][0].name == "kaggle-com"
        assert result.update["active_skill_files"][0].content.strip()
        assert "Skill 'kaggle-com' loaded." in _text(result)


class TestLoadedSkillsReachTheConversation:
    """A loaded skill is a message after the step, not part of the system prompt:
    the prompt before it stays the same, so the provider's prompt cache holds."""

    async def test_a_skill(self, store: BaseSkillStore) -> None:
        [message] = await _delivered(store, skill_name="alpha")
        assert (message.skill, message.path) == ("alpha", None)
        assert "alpha body" in str(message.content)

    async def test_a_skill_then_its_file(self, store: BaseSkillStore) -> None:
        messages = await _delivered(store, skill_name="alpha", file="references/deep.md")
        assert [(m.skill, m.path) for m in messages] == [
            ("alpha", None),
            ("alpha", "references/deep.md"),
        ]

    async def test_a_file_of_the_loaded_skill(self, store: BaseSkillStore) -> None:
        state = AgentState(active_skills=[Skill(name="alpha", content="x")])
        [message] = await _delivered(store, state=state, file="references/deep.md")
        assert "alpha deep dive" in str(message.content)

    async def test_the_tool_says_where_it_is(self, store: BaseSkillStore) -> None:
        assert "next message" in _text(await _load(store, skill_name="alpha"))

    async def test_nothing_when_already_loaded(self, store: BaseSkillStore) -> None:
        state = AgentState(
            active_skills=[Skill(name="alpha", content="x")],
            active_skill_files=[SkillFile(skill="alpha", path="references/deep.md", content="y")],
        )
        assert await _delivered(store, state=state, skill_name="alpha") == []
        assert await _delivered(store, state=state, file="references/deep.md") == []

    async def test_nothing_on_an_error(self, store: BaseSkillStore) -> None:
        assert await _delivered(store, skill_name="gamma") == []
        assert await _delivered(store, skill_name="alpha", file="references/nope.md") == []
