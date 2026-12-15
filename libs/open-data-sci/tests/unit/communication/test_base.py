"""Unit tests for opendatasci.communication.base."""

from datetime import datetime, timezone

from opendatasci.communication import InterAgentMessage, new_agent_id
from opendatasci.communication.base import to_agent_to_agent_message


class TestNewAgentId:
    def test_short_and_unique(self) -> None:
        ids = {new_agent_id() for _ in range(100)}
        assert len(ids) == 100
        assert all(len(i) == 8 and int(i, 16) >= 0 for i in ids)


class TestToAgentToAgentMessage:
    def test_recipient_sees_metadata_then_who_messaged(self) -> None:
        message = InterAgentMessage(
            message_id="m1",
            sender_id="3f9c2a7e",
            content="Done with sales.csv.",
            sent_at=datetime(2026, 12, 6, 9, 0, tzinfo=timezone.utc),
        )
        metadata, text = to_agent_to_agent_message(message).render().content
        assert metadata["text"].startswith("<message_metadata><origin>agent</origin>")
        assert text["text"] == "Agent 3f9c2a7e messaged you:\n\nDone with sales.csv."
        assert text["text"] == message.for_recipient()
