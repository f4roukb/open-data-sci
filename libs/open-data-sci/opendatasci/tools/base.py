"""Base class for OpenDataSci tools."""

from abc import abstractmethod
from pathlib import Path
from typing import Annotated, Any, override

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import Discriminator, Tag, TypeAdapter

from opendatasci._utils.casing_utils import camel_to_snake_keys
from opendatasci._utils.fs_utils import TOOL_OUTPUTS_INBOX_DIR
from opendatasci._utils.text_utils import clip_output
from opendatasci.inboxes.base import BaseInbox, MemoryInbox
from opendatasci.inboxes.desktop import DesktopInbox
from opendatasci.memory.messages import SkillMessage, ToolOutputMessage


class OpenDataSciBaseTool(BaseTool):
    """Base class for async-only OpenDataSci tools.

    Subclasses set the usual :class:`BaseTool` fields (``name``,
    ``description``, ``args_schema``) as class attributes. A tool with a fixed
    name declares it once, as ``TOOL_NAME: ClassVar[str] = "..."`` followed by
    ``name: str = TOOL_NAME``, so other modules can refer to it by class.
    Subclasses also declare any bound dependencies (sandbox, skill store,
    config, ...) as additional pydantic fields, and implement :meth:`_arun`
    with the tool's actual behavior.
    Every tool in this codebase is async-only; ``_run`` is intentionally not
    supported.
    """

    @override
    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"'{self.name}' only supports async execution (_arun).")

    @abstractmethod
    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        """Execute the tool."""
        ...

    @override
    async def arun(self, *args: Any, **kwargs: Any) -> Any:
        """Run the tool, with a result that is too long for the model clipped."""
        result = await super().arun(*args, **kwargs)
        if isinstance(result, str):
            return clip_output(result)
        if isinstance(result, ToolMessage) and isinstance(result.content, str):
            result.content = clip_output(result.content)
        return result

    @override
    def _parse_input(
        self, tool_input: str | dict[str, Any], tool_call_id: str | None
    ) -> str | dict[str, Any]:
        """Normalize camelCase argument keys before validation.

        Some models emit camelCase keys for multi-word snake_case parameters
        (e.g. ``requestApproval`` for ``request_approval``) despite the tool
        schema advertising the snake_case name. Left uncorrected, LangChain's
        ``BaseTool._parse_input`` silently drops the value: it re-derives the
        validated dict by intersecting field names against the *original*
        input's keys, so a value that only validated via a camelCase alias
        still gets filtered out. Normalizing keys up front sidesteps that
        entirely.
        """
        if isinstance(tool_input, dict):
            tool_input = camel_to_snake_keys(tool_input)
        return super()._parse_input(tool_input, tool_call_id)


ToolOutput = ToolOutputMessage | SkillMessage
"""What a tool leaves for the model."""


def _tool_output_kind(value: Any) -> str:
    if isinstance(value, dict):
        return "skill" if "skill" in value else "tool"
    return "skill" if isinstance(value, SkillMessage) else "tool"


# Both are human messages, alike but for a skill's fields: told apart by those.
_TOOL_OUTPUT: TypeAdapter[ToolOutput] = TypeAdapter(
    Annotated[
        Annotated[SkillMessage, Tag("skill")] | Annotated[ToolOutputMessage, Tag("tool")],
        Discriminator(_tool_output_kind),
    ]
)


def desktop_tool_outputs_inbox(session_temp_dir: Path, agent_id: str) -> DesktopInbox[ToolOutput]:
    """The inbox of agent *agent_id*'s tool outputs, in its session's temp folder."""
    return DesktopInbox(session_temp_dir / TOOL_OUTPUTS_INBOX_DIR / agent_id, _TOOL_OUTPUT)


class ToolOutputQueue:
    """Messages tools leave for the model, delivered after their step.

    Some outputs can't go in a tool result: most providers take images only in
    user messages, and a user message can't come between the results of one
    step's tool calls. Tools put such outputs here, and the agent's
    synchronization step delivers them, with the other updates that arrive
    mid-turn (finished background tasks, messages from other agents). A skill
    the agent loads reaches it the same way, so the system prompt never changes.

    Args:
        inbox: Where they wait for the next step (e.g.
            :func:`desktop_tool_outputs_inbox`); by default in this process's
            memory, lost with it.
    """

    def __init__(self, inbox: BaseInbox[ToolOutput] | None = None) -> None:
        self._inbox: BaseInbox[ToolOutput] = inbox or MemoryInbox()

    async def put(self, message: ToolOutput) -> None:
        """Leave *message* for the model."""
        await self._inbox.write(message)

    async def pull(self) -> list[ToolOutput]:
        """The messages left since the last pull, oldest first."""
        return await self._inbox.read()
