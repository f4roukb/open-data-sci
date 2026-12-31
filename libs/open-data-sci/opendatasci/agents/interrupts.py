"""The requests that pause the agent until the user answers.

A tool asks with :func:`ask_user`, which pauses the graph with the request as
plain JSON, so that any checkpointer can store it; :func:`pending_request`
reads it back.
"""

from enum import StrEnum
from typing import Annotated, Any, Literal

from langgraph.types import interrupt
from pydantic import Field, TypeAdapter

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel


class InterruptKind(StrEnum):
    """Identifies what kind of answer a paused interrupt is waiting for."""

    INPUT_REQUIRED = "input"
    APPROVAL_REQUIRED = "command_approval"


class ApprovalRequest(FrozenStrictBaseModel):
    """Asks the user to approve an action; answered with a ``bool``.

    Attributes:
        command: The action, e.g. the command to run.
        description: What it does, addressed to the user; may hold Markdown links.
        heads_up: Its potential negative impact, or empty.
    """

    kind: Literal[InterruptKind.APPROVAL_REQUIRED] = InterruptKind.APPROVAL_REQUIRED
    command: str
    description: str
    heads_up: str = ""


class InputRequest(FrozenStrictBaseModel):
    """Asks the user a question; answered with a ``str``.

    Attributes:
        question: The question.
        choices: The suggested answers.
    """

    kind: Literal[InterruptKind.INPUT_REQUIRED] = InterruptKind.INPUT_REQUIRED
    question: str
    choices: list[str]


InterruptRequest = Annotated[ApprovalRequest | InputRequest, Field(discriminator="kind")]

_REQUEST: TypeAdapter[InterruptRequest] = TypeAdapter(InterruptRequest)


def ask_user(request: ApprovalRequest | InputRequest) -> Any:
    """Pause the agent on *request* until the user answers. Call it from a tool.

    When the user has answered, the tool runs again from its start, and this
    returns the answer instead of pausing. So do nothing that can't be repeated
    before calling it.

    Returns:
        A ``bool`` for an :class:`ApprovalRequest`, a ``str`` for an :class:`InputRequest`.
    """
    return interrupt(request.model_dump(mode="json"))


def pending_request(value: object) -> InterruptRequest:
    """Read back the request that :func:`ask_user` paused the graph with, from the
    ``value`` of LangGraph's interrupt.

    Raises:
        pydantic.ValidationError: If *value* is not a request.
    """
    return _REQUEST.validate_python(value)
