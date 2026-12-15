"""Unit tests for opendatasci.context.okf (Open Knowledge Format helpers)."""

import datetime as dt

from opendatasci._utils.frontmatter import split_frontmatter
from opendatasci.context import okf

NOW = dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc)


class TestConcept:
    def test_sets_okf_fields(self) -> None:
        meta = okf.concept(
            {},
            type="Dataset Notes",
            title="Notes on a.csv",
            resource="a.csv",
            content_hash="h",
            now=NOW,
        )
        assert meta["type"] == "Dataset Notes"
        assert meta["title"] == "Notes on a.csv"
        assert meta["resource"] == "a.csv"
        assert meta["generated"]["by"].startswith("opendatasci/")
        assert meta["generated"]["at"] == "2026-06-01T00:00:00+00:00"
        assert meta[okf.CONTENT_HASH_KEY] == "h"

    def test_type_comes_first(self) -> None:
        meta = okf.concept({}, type="T", title="t", resource="r", content_hash="h", now=NOW)
        assert next(iter(meta)) == "type"

    def test_keeps_fields_added_by_people(self) -> None:
        existing = {
            "type": "Dataset Notes",
            "tags": ["sales"],
            "verified": [{"by": "human:ana", "at": "2026-01-01T00:00:00+00:00"}],
        }
        meta = okf.concept(
            existing, type="Dataset Notes", title="t", resource="r", content_hash="h", now=NOW
        )
        assert meta["tags"] == ["sales"]
        assert meta["verified"] == existing["verified"]


class TestNotices:
    def test_none_for_plain_concept(self) -> None:
        assert okf.notices({"type": "Dataset Notes"}, NOW) == []

    def test_deprecated(self) -> None:
        assert okf.notices({"status": "deprecated"}, NOW) == ["deprecated"]

    def test_deprecated_with_successor(self) -> None:
        meta = {"status": "deprecated", "superseded_by": "datasets/x/notes"}
        assert okf.notices(meta, NOW) == ["deprecated, superseded by datasets/x/notes"]

    def test_draft_and_stable_are_not_reported(self) -> None:
        assert okf.notices({"status": "draft"}, NOW) == []
        assert okf.notices({"status": "stable"}, NOW) == []

    def test_stale_once_stale_after_has_passed(self) -> None:
        notices = okf.notices({"stale_after": "2026-06-01T00:00:00Z"}, NOW)
        assert notices == ["stale since 2026-06-01T00:00:00+00:00"]

    def test_not_stale_before_stale_after(self) -> None:
        assert okf.notices({"stale_after": "2026-06-02T00:00:00Z"}, NOW) == []

    def test_stale_after_as_yaml_date_or_datetime(self) -> None:
        assert okf.notices({"stale_after": dt.date(2026, 5, 1)}, NOW) != []
        assert okf.notices({"stale_after": dt.datetime(2026, 5, 1)}, NOW) != []

    def test_unparseable_stale_after_is_ignored(self) -> None:
        assert okf.notices({"stale_after": "soon"}, NOW) == []

    def test_current_human_review(self) -> None:
        meta = {
            "generated": {"by": "opendatasci/1", "at": "2026-01-01T00:00:00Z"},
            "verified": [{"by": "human:ana", "at": "2026-02-01T00:00:00Z"}],
        }
        assert okf.notices(meta, NOW) == ["human-reviewed by human:ana"]

    def test_review_older_than_the_content_does_not_count(self) -> None:
        meta = {
            "generated": {"by": "opendatasci/1", "at": "2026-03-01T00:00:00Z"},
            "verified": [{"by": "human:ana", "at": "2026-02-01T00:00:00Z"}],
        }
        assert okf.notices(meta, NOW) == []

    def test_machine_verification_is_not_a_human_review(self) -> None:
        meta = {"verified": [{"by": "process:ci", "at": "2026-02-01T00:00:00Z"}]}
        assert okf.notices(meta, NOW) == []

    def test_malformed_verified_is_ignored(self) -> None:
        assert okf.notices({"verified": "yes"}, NOW) == []
        assert okf.notices({"verified": ["human:ana"]}, NOW) == []

    def test_several_notices(self) -> None:
        meta = {"status": "deprecated", "stale_after": "2026-01-01"}
        assert okf.notices(meta, NOW) == ["deprecated", "stale since 2026-01-01T00:00:00+00:00"]


class TestRenderIndex:
    def test_bundle_metadata(self) -> None:
        meta, _ = split_frontmatter(okf.render_index([]))
        assert meta["okf_version"] == okf.OKF_VERSION
        assert "type" not in meta

    def test_lists_concepts_sorted_by_path(self) -> None:
        index = okf.render_index(
            [
                ("datasets/b/notes.md", {"type": "Dataset Notes", "title": "Notes on b.csv"}),
                ("datasets/a/profile.md", {"type": "Dataset Profile", "title": "Profile of a"}),
            ]
        )
        _, body = split_frontmatter(index)
        assert "- [Profile of a](datasets/a/profile.md) — Dataset Profile" in body
        assert body.index("datasets/a/") < body.index("datasets/b/")

    def test_untitled_concept_uses_its_path(self) -> None:
        _, body = split_frontmatter(okf.render_index([("x/y.md", {"type": "T"})]))
        assert "- [x/y](x/y.md) — T" in body
