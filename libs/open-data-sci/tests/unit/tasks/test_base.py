"""Unit tests for opendatasci.tasks.base."""

from uuid import uuid4

from opendatasci._utils.text_utils import MAX_OUTPUT_CHARS
from opendatasci.tasks.base import (
    MAX_ACTIVITY_ENTRY_LEN,
    BackgroundTaskRecord,
    BackgroundTaskStatus,
    BackgroundTaskUpdate,
    BackgroundTaskUpdateKind,
    truncate_activity,
)


class TestToMessage:
    def test_a_huge_result_is_clipped(self) -> None:
        update = BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=uuid4(),
            kind=BackgroundTaskUpdateKind.COMPLETED,
            summary="s",
            status=BackgroundTaskStatus.COMPLETED,
            result="x" * 10 * MAX_OUTPUT_CHARS,
        )
        text = update.to_message().content[0]["text"]
        assert len(text) < 2 * MAX_OUTPUT_CHARS
        assert "characters left out" in text

    def test_progress_kind_states_monitor_id_and_task_id(self) -> None:
        task_id = uuid4()
        monitor_id = uuid4()
        update = BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=task_id,
            kind=BackgroundTaskUpdateKind.PROGRESS,
            summary="s",
            monitor_id=monitor_id,
            pattern=r"error: \d+",
            matched_texts=["error: 42"],
        )

        text = update.to_message().content[0]["text"]

        assert f"monitor(id={monitor_id})" in text
        assert f"task(id={task_id})" in text
        assert "will not fire again" in text
        assert "Match 0: error: 42" in text

    def test_progress_kind_numbers_multiple_matches(self) -> None:
        update = BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=uuid4(),
            kind=BackgroundTaskUpdateKind.PROGRESS,
            summary="s",
            monitor_id=uuid4(),
            pattern=r"error: \d+",
            matched_texts=["error: 1", "error: 2", "error: 3"],
        )

        text = update.to_message().content[0]["text"]

        assert "Match 0: error: 1" in text
        assert "Match 1: error: 2" in text
        assert "Match 2: error: 3" in text

    def test_completed_kind_states_result(self) -> None:
        update = BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=uuid4(),
            kind=BackgroundTaskUpdateKind.COMPLETED,
            summary="s",
            status=BackgroundTaskStatus.COMPLETED,
            result="the answer",
        )

        text = update.to_message().content[0]["text"]

        assert "the answer" in text

    def test_failed_kind_states_error(self) -> None:
        update = BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=uuid4(),
            kind=BackgroundTaskUpdateKind.COMPLETED,
            summary="s",
            status=BackgroundTaskStatus.FAILED,
            error="boom",
        )

        text = update.to_message().content[0]["text"]

        assert "boom" in text

    def test_cancelled_kind_states_cancelled(self) -> None:
        update = BackgroundTaskUpdate(
            update_id=uuid4(),
            task_id=uuid4(),
            kind=BackgroundTaskUpdateKind.COMPLETED,
            summary="s",
            status=BackgroundTaskStatus.CANCELLED,
        )

        text = update.to_message().content[0]["text"]

        assert "cancelled" in text


class TestToMarkdown:
    def test_renders_summary_id_status_and_result(self) -> None:
        task_id = uuid4()
        record = BackgroundTaskRecord(
            task_id=task_id,
            summary="Train model",
            status=BackgroundTaskStatus.COMPLETED,
            result="accuracy 0.9",
        )

        assert record.to_markdown() == (
            f"# Train model\n\ntask_id: {task_id}\nstatus: completed\n\n## Result\n\naccuracy 0.9\n"
        )


class TestTruncateActivity:
    def test_short_entry_unchanged(self) -> None:
        assert truncate_activity("ok") == "ok"

    def test_long_entry_cut_and_marked(self) -> None:
        entry = truncate_activity("x" * (MAX_ACTIVITY_ENTRY_LEN + 1))
        assert entry == "x" * MAX_ACTIVITY_ENTRY_LEN + "... (truncated)"
