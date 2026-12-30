"""The plan the agent recorded when it left plan mode."""

from datetime import datetime, timezone

from pydantic import Field

from opendatasci._utils.mixins import LLMDigestibleMixin
from opendatasci._utils.pydantic_utils import MutableStrictBaseModel


class Plan(MutableStrictBaseModel, LLMDigestibleMixin):
    """A plan, kept in the conversation and recalled on every turn."""

    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def to_content(self) -> str:
        return f"<current_plan>\n{self.content}\n</current_plan>"
