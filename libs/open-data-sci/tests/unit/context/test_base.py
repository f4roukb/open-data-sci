"""Unit tests for opendatasci.context.base helpers."""

from opendatasci.context.base import append_notes, render_dataset_info


class TestAppendNotes:
    def test_starts_new_notes(self) -> None:
        assert append_notes(None, "  first  ") == "first\n"

    def test_blank_existing_is_replaced(self) -> None:
        assert append_notes("  \n", "first") == "first\n"

    def test_appends_after_blank_line(self) -> None:
        assert append_notes("first\n\n", "second") == "first\n\nsecond\n"


class TestRenderDatasetInfo:
    def test_without_notes_or_profile(self) -> None:
        text = render_dataset_info("a.csv", notes=None, profile=None)
        assert text == "# DATASET NOTES: a.csv\n\n_No notes recorded yet._\n"

    def test_profile_comes_before_notes(self) -> None:
        text = render_dataset_info("a.csv", notes=({}, "my notes\n"), profile=({}, "my profile\n"))
        assert text == "# DATASET PROFILING\n\nmy profile\n\n---\n\n# DATASET NOTES\n\nmy notes\n"

    def test_shows_notices(self) -> None:
        text = render_dataset_info("a.csv", notes=({"status": "deprecated"}, "old\n"), profile=None)
        assert "> **Status:** deprecated" in text
