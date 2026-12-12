"""Unit tests for opendatasci.tools.base."""

from typing import Any, ClassVar

import opendatasci.tools.factory  # noqa: F401  (imports every tool module)
from opendatasci.tools.base import OpenDataSciBaseTool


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
            "render_image",
            "list_python_packages",
            "install_from_pypi",
            "query_database",
            "web_search",
            "fetch_url",
            "ask_user_mcq",
            "read_file",
            "edit_file",
            "write_file",
            "list_agents",
            "message_agent",
        }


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
