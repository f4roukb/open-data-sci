"""Unit tests for opendatasci.tools.workspace."""

from pathlib import Path

import pytest

from opendatasci.tools.workspace import create_workspace_tools

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_tool(workspace_path: Path | None):
    tools = create_workspace_tools(workspace_path)
    return tools[0]


def _get_grep(workspace_path: Path | None):
    return next(t for t in create_workspace_tools(workspace_path) if t.name == "grep")


async def _grep(workspace_path: Path | None, pattern: str, **kwargs) -> str:
    args = {"pattern": pattern, "summary": "Searching", "communication": "searching", **kwargs}
    return await _get_grep(workspace_path).ainvoke(args)


# ---------------------------------------------------------------------------
# create_workspace_tools – structure
# ---------------------------------------------------------------------------


class TestGetWorkspaceToolsStructure:
    def test_returns_list_workspace_files_and_grep(self) -> None:
        tools = create_workspace_tools(None)
        assert [t.name for t in tools] == ["list_workspace_files", "grep"]

    def test_tool_name_is_list_workspace_files(self) -> None:
        tools = create_workspace_tools(None)
        assert tools[0].name == "list_workspace_files"


# ---------------------------------------------------------------------------
# list_workspace_files
# ---------------------------------------------------------------------------


class TestListWorkspaceFiles:
    @pytest.mark.asyncio
    async def test_no_workspace_path_returns_no_active_workspace(self) -> None:
        tool = _get_tool(None)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert "No active workspace" in result

    @pytest.mark.asyncio
    async def test_empty_directory_returns_is_empty_message(self, tmp_path: Path) -> None:
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert "empty" in result.lower()

    @pytest.mark.asyncio
    async def test_lists_files_with_absolute_paths(self, tmp_path: Path) -> None:
        f = tmp_path / "data.csv"
        f.write_bytes(b"a,b,c\n1,2,3\n")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert str(f) in result

    @pytest.mark.asyncio
    async def test_does_not_list_files_with_relative_paths(self, tmp_path: Path) -> None:
        (tmp_path / "data.csv").write_bytes(b"a,b,c\n1,2,3\n")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        lines_with_csv = [line for line in result.splitlines() if "data.csv" in line]
        assert lines_with_csv, "data.csv not found in output"
        assert all(str(tmp_path) in line for line in lines_with_csv)

    @pytest.mark.asyncio
    async def test_includes_workspace_name_in_output(self, tmp_path: Path) -> None:
        (tmp_path / "file.txt").write_text("hello")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert tmp_path.name in result

    @pytest.mark.asyncio
    async def test_shows_directory_with_absolute_path_and_trailing_slash(
        self, tmp_path: Path
    ) -> None:
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        (subdir / "nested.txt").write_text("x")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert f"{subdir}/" in result

    @pytest.mark.asyncio
    async def test_shows_nested_file_with_absolute_path(self, tmp_path: Path) -> None:
        subdir = tmp_path / "subdir"
        subdir.mkdir()
        nested = subdir / "nested.txt"
        nested.write_text("x")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert str(nested) in result

    @pytest.mark.asyncio
    async def test_excludes_hidden_directories(self, tmp_path: Path) -> None:
        hidden = tmp_path / ".opendatasci"
        hidden.mkdir()
        (hidden / "secret.json").write_text("{}")
        (tmp_path / "visible.csv").write_text("data")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert ".opendatasci" not in result
        assert "secret.json" not in result

    @pytest.mark.asyncio
    async def test_excludes_hidden_files(self, tmp_path: Path) -> None:
        (tmp_path / ".hidden_file").write_text("hidden")
        (tmp_path / "visible.txt").write_text("visible")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert ".hidden_file" not in result

    @pytest.mark.asyncio
    async def test_shows_file_size_in_bytes_for_small_file(self, tmp_path: Path) -> None:
        (tmp_path / "small.txt").write_bytes(b"hello")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert " B" in result

    @pytest.mark.asyncio
    async def test_shows_file_size_in_kb_for_medium_file(self, tmp_path: Path) -> None:
        (tmp_path / "medium.dat").write_bytes(b"x" * 2048)
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert "KB" in result

    @pytest.mark.asyncio
    async def test_shows_file_size_in_mb_for_large_file(self, tmp_path: Path) -> None:
        (tmp_path / "large.dat").write_bytes(b"x" * (2 * 1024 * 1024))
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert "MB" in result

    @pytest.mark.asyncio
    async def test_multiple_files_all_listed_with_absolute_paths(self, tmp_path: Path) -> None:
        files = [tmp_path / name for name in ("a.csv", "b.txt", "c.json")]
        for f in files:
            f.write_text("data")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        for f in files:
            assert str(f) in result

    @pytest.mark.asyncio
    async def test_nested_files_listed_with_absolute_paths(self, tmp_path: Path) -> None:
        subdir = tmp_path / "models"
        subdir.mkdir()
        model = subdir / "model.pkl"
        model.write_bytes(b"\x80")
        tool = _get_tool(tmp_path)
        result = await tool.ainvoke({"summary": "Listing files", "communication": "listing"})
        assert str(model) in result


# ---------------------------------------------------------------------------
# grep
# ---------------------------------------------------------------------------


class TestGrep:
    @pytest.mark.asyncio
    async def test_no_workspace_path_returns_no_active_workspace(self) -> None:
        assert "No active workspace" in await _grep(None, "x")

    @pytest.mark.asyncio
    async def test_reports_matches_with_relative_path_and_line_number(self, tmp_path: Path) -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.py").write_text("import os\nx = load_data()\n")
        result = await _grep(tmp_path, "load_data")
        assert "src/a.py:2: x = load_data()" in result
        assert "import os" not in result

    @pytest.mark.asyncio
    async def test_pattern_is_a_regex(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("foo1\nfoo\nbar22\n")
        result = await _grep(tmp_path, r"\w+\d+")
        assert "a.txt:1: foo1" in result
        assert "a.txt:3: bar22" in result
        assert "a.txt:2:" not in result

    @pytest.mark.asyncio
    async def test_invalid_regex_returns_error(self, tmp_path: Path) -> None:
        assert "Invalid pattern" in await _grep(tmp_path, "(")

    @pytest.mark.asyncio
    async def test_no_match_says_so(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("hello\n")
        assert "No matches" in await _grep(tmp_path, "absent")

    @pytest.mark.asyncio
    async def test_ignore_case(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("Hello\n")
        assert "No matches" in await _grep(tmp_path, "hello")
        assert "a.txt:1: Hello" in await _grep(tmp_path, "hello", ignore_case=True)

    @pytest.mark.asyncio
    async def test_glob_filters_file_names(self, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.py").write_text("target\n")
        (tmp_path / "b.md").write_text("target\n")
        result = await _grep(tmp_path, "target", glob="*.py")
        assert "sub/a.py:1:" in result
        assert "b.md" not in result

    @pytest.mark.asyncio
    async def test_path_restricts_search_to_a_subdirectory(self, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "a.txt").write_text("target\n")
        (tmp_path / "b.txt").write_text("target\n")
        result = await _grep(tmp_path, "target", path="sub")
        assert "sub/a.txt:1:" in result
        assert "b.txt" not in result

    @pytest.mark.asyncio
    async def test_path_may_be_a_single_file(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("target\n")
        (tmp_path / "b.txt").write_text("target\n")
        result = await _grep(tmp_path, "target", path="a.txt")
        assert "a.txt:1:" in result
        assert "b.txt" not in result

    @pytest.mark.asyncio
    async def test_path_outside_workspace_is_refused(self, tmp_path: Path) -> None:
        workspace = tmp_path / "ws"
        workspace.mkdir()
        (tmp_path / "secret.txt").write_text("target\n")
        result = await _grep(workspace, "target", path="../secret.txt")
        assert "outside the workspace" in result
        assert "secret.txt:1:" not in result

    @pytest.mark.asyncio
    async def test_missing_path_returns_error(self, tmp_path: Path) -> None:
        assert "not found" in await _grep(tmp_path, "x", path="nope")

    @pytest.mark.asyncio
    async def test_skips_hidden_files_and_directories(self, tmp_path: Path) -> None:
        (tmp_path / ".opendatasci").mkdir()
        (tmp_path / ".opendatasci" / "state.json").write_text("target\n")
        (tmp_path / ".env").write_text("target\n")
        assert "No matches" in await _grep(tmp_path, "target")

    @pytest.mark.asyncio
    async def test_skips_binary_files(self, tmp_path: Path) -> None:
        (tmp_path / "blob.bin").write_bytes(b"target\x00\xff\xfe")
        (tmp_path / "a.txt").write_text("target\n")
        result = await _grep(tmp_path, "target")
        assert "a.txt:1:" in result
        assert "blob.bin" not in result

    @pytest.mark.asyncio
    async def test_truncates_long_lines(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("target" + "x" * 5000 + "\n")
        result = await _grep(tmp_path, "target")
        assert len(result) < 1000

    @pytest.mark.asyncio
    async def test_caps_the_number_of_matches(self, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("target\n" * 1000)
        result = await _grep(tmp_path, "target")
        assert result.count("a.txt:") == 200
        assert "truncated" in result
