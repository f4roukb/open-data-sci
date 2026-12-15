"""Unit tests for opendatasci.agents.interrupts."""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from opendatasci.agents.interrupts import (
    ApprovalRequest,
    InputRequest,
    ask_user,
    pending_request,
)

_APPROVAL = {
    "kind": "command_approval",
    "command": "rm x",
    "description": "Deletes x.",
    "heads_up": "x is gone.",
}
_INPUT = {"kind": "input", "question": "Which?", "choices": ["a", "b"]}


def test_a_request_is_stored_as_plain_json() -> None:
    """Checkpointers store the interrupt value: plain JSON keeps it portable."""
    with patch("opendatasci.agents.interrupts.interrupt", return_value=True) as mock_intr:
        answer = ask_user(
            ApprovalRequest(command="rm x", description="Deletes x.", heads_up="x is gone.")
        )
    assert answer is True
    mock_intr.assert_called_once_with(_APPROVAL)
    with patch("opendatasci.agents.interrupts.interrupt", return_value="a") as mock_intr:
        ask_user(InputRequest(question="Which?", choices=["a", "b"]))
    mock_intr.assert_called_once_with(_INPUT)


def test_a_stored_request_is_read_back_by_its_kind() -> None:
    assert pending_request(_APPROVAL) == ApprovalRequest(
        command="rm x", description="Deletes x.", heads_up="x is gone."
    )
    assert pending_request(_INPUT) == InputRequest(question="Which?", choices=["a", "b"])


@pytest.mark.parametrize(
    "value", [{"kind": "other"}, {**_INPUT, "choices": "a"}, {**_APPROVAL, "extra": 1}, None]
)
def test_an_unknown_request_is_refused(value: object) -> None:
    with pytest.raises(ValidationError):
        pending_request(value)
