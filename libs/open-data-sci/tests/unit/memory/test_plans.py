"""Unit tests for opendatasci.memory.plans."""

from datetime import datetime, timezone

from opendatasci._utils.mixins import LLMDigestibleMixin
from opendatasci.memory.plans import Plan


class TestPlan:
    def test_is_llm_digestible(self) -> None:
        assert isinstance(Plan(content="x"), LLMDigestibleMixin)

    def test_to_content_wraps_in_current_plan_tags(self) -> None:
        assert Plan(content="Step 1").to_content() == "<current_plan>\nStep 1\n</current_plan>"

    def test_created_at_defaults_to_now_in_utc(self) -> None:
        before = datetime.now(timezone.utc)
        plan = Plan(content="x")
        assert before <= plan.created_at <= datetime.now(timezone.utc)
