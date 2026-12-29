"""Unit tests for opendatasci.tools.base."""

import inspect
from pathlib import Path
from typing import Any, ClassVar, get_args

import opendatasci.tools.factory  # noqa: F401  (imports every tool module)
from opendatasci._utils.text_utils import MAX_OUTPUT_CHARS
from opendatasci.memory.messages import ToolOutputMessage
from opendatasci.tools.base import OpenDataSciBaseTool, ToolOutputQueue


class _EchoTool(OpenDataSciBaseTool):
    TOOL_NAME: ClassVar[str] = "echo"
    name: str = TOOL_NAME
    description: str = "Echo."

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        return None


def opendatasci_tool_classes() -> list[type[OpenDataSciBaseTool]]:
    """Every concrete tool class the package defines."""
    found, pending = [], list(OpenDataSciBaseTool.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if cls.__module__.startswith("opendatasci.") and "TOOL_NAME" in vars(cls):
            found.append(cls)
    return found


class _LongTool(OpenDataSciBaseTool):
    TOOL_NAME: ClassVar[str] = "long"
    name: str = TOOL_NAME
    description: str = "Return a lot."

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        return "x" * 10 * MAX_OUTPUT_CHARS


class TestLongResults:
    """One huge result would overflow the model's context, and with it every later request."""

    async def test_a_tool_call_gets_a_clipped_result(self) -> None:
        message = await _LongTool().ainvoke(
            {"type": "tool_call", "id": "1", "name": "long", "args": {}}
        )
        assert message.tool_call_id == "1"
        assert len(message.content) < 2 * MAX_OUTPUT_CHARS
        assert "characters left out" in message.content

    async def test_a_direct_call_gets_a_clipped_result(self) -> None:
        assert len(await _LongTool().ainvoke({})) < 2 * MAX_OUTPUT_CHARS


class TestToolName:
    def test_name_is_the_class_tool_name(self) -> None:
        assert _EchoTool().name == "echo"

    def test_tool_name_is_readable_on_the_class(self) -> None:
        assert _EchoTool.TOOL_NAME == "echo"

    def test_every_tool_class_has_a_name(self) -> None:
        names = {cls.TOOL_NAME for cls in opendatasci_tool_classes()}
        assert names == {
            "execute",
            "load_skill",
            "list_skills",
            "switch_mode",
            "exit_plan_mode",
            "exit_self_review_mode",
            "exit_notebook_mode",
            "list_notebooks",
            "grep_notebook",
            "read_notebook",
            "read_notebook_cell",
            "edit_notebook_cell",
            "modify_notebook_cell_type",
            "delete_notebook_cell",
            "move_notebook_cell",
            "clear_notebook_outputs",
            "execute_notebook_cell",
            "restart_notebook_kernel",
            "interrupt_notebook_kernel",
            "exit_computer_use_mode",
            "open_file_on_screen",
            "list_desktop_windows",
            "take_screenshot",
            "task",
            "check_task",
            "list_tasks",
            "stop_task",
            "monitor_task",
            "read_dataset_info",
            "update_dataset_info",
            "profile_dataset",
            "list_workspace_files",
            "grep",
            "list_python_packages",
            "install_from_pypi",
            "query_database",
            "web_search",
            "fetch_url",
            "ask_user_mcq",
            "read_file",
            "view_image",
            "edit_file",
            "write_file",
            "list_agents",
            "message_agent",
        }


_SEES_ONLY = "The user sees only these updates and your final answer"
_LEAVE_OUT = "leave it out when there's nothing new to say"


def test_every_communication_follows_on_from_the_previous_ones() -> None:
    """Updates read as one story, not as independent messages (see the TUI's
    Display > Tool calls setting, which shows only these by default)."""
    undescribed = [
        cls.TOOL_NAME
        for cls in opendatasci_tool_classes()
        if hasattr(cls, "CallArgs")
        and "communication" in cls.CallArgs.model_fields
        and cls.model_fields["description"].default  # execute builds its own (test_coding)
        and "follows on from your previous ones" not in cls.model_fields["description"].default
    ]
    assert undescribed == []


def test_every_communication_says_the_user_sees_only_the_updates_and_the_answer() -> None:
    """With tool calls hidden, the updates are all the user sees until the answer."""
    undescribed = [
        cls.TOOL_NAME
        for cls in opendatasci_tool_classes()
        if hasattr(cls, "CallArgs")
        and "communication" in cls.CallArgs.model_fields
        and cls.model_fields["description"].default  # execute builds its own (test_coding)
        and _SEES_ONLY not in " ".join(cls.model_fields["description"].default.split())
    ]
    assert undescribed == []


def _tools_with_communication() -> list[type[OpenDataSciBaseTool]]:
    return [
        cls
        for cls in opendatasci_tool_classes()
        if hasattr(cls, "CallArgs") and "communication" in cls.CallArgs.model_fields
    ]


def test_communication_is_optional_in_every_tool() -> None:
    """Sometimes there's nothing new to say: the model may leave it out or send null."""
    required = [
        cls.TOOL_NAME
        for cls in _tools_with_communication()
        if (field := cls.CallArgs.model_fields["communication"]).is_required()
        or field.default is not None
        or type(None) not in get_args(field.annotation)
    ]
    assert required == []


def test_every_tool_runs_without_communication() -> None:
    """LangChain passes only the arguments the model sent, so ``_arun`` needs a default."""
    without_default = [
        cls.TOOL_NAME
        for cls in _tools_with_communication()
        if (param := inspect.signature(cls._arun).parameters.get("communication")) is not None
        and param.default is inspect.Parameter.empty
    ]
    assert without_default == []


def test_every_communication_says_it_can_be_left_out() -> None:
    undescribed = [
        cls.TOOL_NAME
        for cls in _tools_with_communication()
        if cls.model_fields["description"].default  # execute builds its own (test_coding)
        and _LEAVE_OUT not in " ".join(cls.model_fields["description"].default.split())
    ]
    assert undescribed == []


def _output(text: str) -> ToolOutputMessage:
    return ToolOutputMessage(content=[{"type": "text", "text": text}])


class TestToolOutputQueue:
    async def test_pull_returns_the_messages_oldest_first(self) -> None:
        queue = ToolOutputQueue()
        first, second = _output("first"), _output("second")
        await queue.put(first)
        await queue.put(second)
        assert await queue.pull() == [first, second]

    async def test_pull_empties_the_queue(self) -> None:
        queue = ToolOutputQueue()
        await queue.put(_output("screenshot"))
        await queue.pull()
        assert await queue.pull() == []

    async def test_a_desktop_queue_keeps_them_for_another_one_of_the_agent(
        self, tmp_path: Path
    ) -> None:
        from opendatasci.memory.messages import SkillMessage
        from opendatasci.tools.base import desktop_tool_outputs_inbox

        skill = SkillMessage(content=[{"type": "text", "text": "how to"}], skill="s", path="p")
        image = ToolOutputMessage(
            content=[{"type": "image", "base64": "AA", "mime_type": "image/png"}]
        )
        queue = ToolOutputQueue(desktop_tool_outputs_inbox(tmp_path, "a1"))
        await queue.put(skill)
        await queue.put(image)
        later = ToolOutputQueue(desktop_tool_outputs_inbox(tmp_path, "a1"))
        assert await later.pull() == [skill, image]
        assert (tmp_path / "inbox" / "tool_outputs" / "a1").is_dir()

    async def test_each_agent_has_its_own(self, tmp_path: Path) -> None:
        from opendatasci.tools.base import desktop_tool_outputs_inbox

        await ToolOutputQueue(desktop_tool_outputs_inbox(tmp_path, "a1")).put(_output("x"))
        assert await ToolOutputQueue(desktop_tool_outputs_inbox(tmp_path, "a2")).pull() == []
