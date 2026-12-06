"""Unit tests for opendatasci._utils.frontmatter."""

from opendatasci._utils.frontmatter import join_frontmatter, split_frontmatter


class TestSplitFrontmatter:
    def test_splits_frontmatter_from_body(self) -> None:
        meta, body = split_frontmatter("---\nname: a\ndescription: b\n---\n# Title\n\nText\n")
        assert meta == {"name": "a", "description": "b"}
        assert body == "# Title\n\nText\n"

    def test_no_frontmatter_returns_whole_text_as_body(self) -> None:
        assert split_frontmatter("# Just text\n") == ({}, "# Just text\n")

    def test_unterminated_frontmatter_is_treated_as_body(self) -> None:
        text = "---\nname: a\n# no closing fence\n"
        assert split_frontmatter(text) == ({}, text)

    def test_invalid_yaml_frontmatter_is_treated_as_body(self) -> None:
        text = "---\nname: [unclosed\n---\nBody\n"
        assert split_frontmatter(text) == ({}, text)

    def test_non_mapping_frontmatter_is_ignored(self) -> None:
        assert split_frontmatter("---\n- a\n- b\n---\nBody\n") == ({}, "Body\n")

    def test_metadata_mapping_is_kept(self) -> None:
        meta, _ = split_frontmatter("---\nname: a\nmetadata:\n  author: x\n---\nBody")
        assert meta["metadata"] == {"author": "x"}


class TestJoinFrontmatter:
    def test_round_trips_through_split(self) -> None:
        meta = {"type": "Dataset Notes", "generated": {"by": "x", "at": "2026-01-01T00:00:00Z"}}
        assert split_frontmatter(join_frontmatter(meta, "# Body\n")) == (meta, "# Body\n")

    def test_keeps_key_order(self) -> None:
        text = join_frontmatter({"type": "A", "title": "B"}, "")
        assert text.index("type:") < text.index("title:")

    def test_empty_body(self) -> None:
        assert split_frontmatter(join_frontmatter({"type": "A"}, "")) == ({"type": "A"}, "")

    def test_body_containing_a_fence_survives(self) -> None:
        body = "a\n---\nb\n"
        assert split_frontmatter(join_frontmatter({"type": "A"}, body)) == ({"type": "A"}, body)
