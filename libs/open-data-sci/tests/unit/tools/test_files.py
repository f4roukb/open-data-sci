"""Unit tests for opendatasci.tools.files (read_file / edit_file / write_file / grep)."""

import base64
import io
from pathlib import Path

import pytest
from langchain_core.tools import BaseTool
from PIL import Image

from opendatasci.memory.messages import ToolOutputMessage
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.files import GrepTool, ViewImageTool, create_file_tools
from opendatasci.workspace.desktop import DesktopWorkspace


class Agent:
    """One agent's file tools; separate instances model separate agents."""

    def __init__(
        self, root: Path, *, agent_messaging: bool = False, readable_dirs: tuple[Path, ...] = ()
    ) -> None:
        tools = create_file_tools(
            DesktopWorkspace(root), agent_messaging=agent_messaging, readable_dirs=readable_dirs
        )
        self._tools: dict[str, BaseTool] = {tool.name: tool for tool in tools}

    async def call(self, name: str, **args: object) -> str:
        return await self._tools[name].ainvoke({"summary": "s", "communication": "c", **args})

    async def read(self, path: str, **args: object) -> str:
        return await self.call("read_file", path=path, **args)

    async def edit(self, path: str, old_text: str, new_text: str, **args: object) -> str:
        return await self.call("edit_file", path=path, old_text=old_text, new_text=new_text, **args)

    async def write(self, path: str, content: str) -> str:
        return await self.call("write_file", path=path, content=content)


@pytest.fixture
def agent(tmp_path: Path) -> Agent:
    return Agent(tmp_path)


def test_tool_names(tmp_path: Path) -> None:
    tools = create_file_tools(DesktopWorkspace(tmp_path), agent_messaging=False)
    assert [tool.name for tool in tools] == ["read_file", "edit_file", "write_file"]


class TestReadFile:
    async def test_returns_numbered_lines(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.py").write_text("x = 1\ny = 2\n")
        assert await agent.read("a.py") == "     1\tx = 1\n     2\ty = 2"

    async def test_offset_and_limit_select_lines(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("".join(f"line {i}\n" for i in range(1, 11)))
        result = await agent.read("a.txt", offset=4, limit=2)
        assert result.startswith("     4\tline 4\n     5\tline 5")
        assert "lines 4-5 of 10" in result

    async def test_reads_100_lines_by_default(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("".join(f"line {i}\n" for i in range(1, 151)))
        result = await agent.read("a.txt")
        assert result.endswith("   100\tline 100\n\n(lines 1-100 of 150; pass offset to read more)")

    async def test_empty_file(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "empty.txt").write_text("")
        assert "empty" in (await agent.read("empty.txt")).lower()

    async def test_missing_file(self, agent: Agent) -> None:
        assert "not found" in (await agent.read("missing.txt")).lower()

    async def test_binary_file_points_to_python(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "data.parquet").write_bytes(b"PAR1\xff\xfe\x00")
        assert "execute" in await agent.read("data.parquet")

    async def test_path_outside_workspace_is_refused(self, agent: Agent) -> None:
        assert "outside the workspace" in await agent.read("../x.txt")


class TestReadFileOutsideTheWorkspace:
    """Files other tools saved outside the workspace (e.g. fetch_url's results)
    are readable by absolute path, read-only."""

    @pytest.fixture
    def results(self, tmp_path: Path) -> Path:
        (tmp_path / "results" / "fetch_url").mkdir(parents=True)
        return tmp_path / "results"

    @pytest.fixture
    def agent(self, tmp_path: Path, results: Path) -> Agent:
        (tmp_path / "ws").mkdir()
        return Agent(tmp_path / "ws", readable_dirs=(results,))

    async def test_reads_a_file_in_a_readable_dir_by_its_absolute_path(
        self, agent: Agent, results: Path
    ) -> None:
        saved = results / "fetch_url" / "0123456789abcdef.txt"
        saved.write_text("hello\n")
        assert await agent.read(str(saved)) == "     1\thello"

    async def test_other_absolute_paths_stay_unreadable(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "secret.txt").write_text("s")
        assert "outside the workspace" in await agent.read(str(tmp_path / "secret.txt"))

    async def test_cannot_climb_out_of_a_readable_dir(
        self, agent: Agent, tmp_path: Path, results: Path
    ) -> None:
        (tmp_path / "secret.txt").write_text("s")
        assert "outside the workspace" in await agent.read(str(results / ".." / "secret.txt"))

    async def test_a_missing_file_is_reported(self, agent: Agent, results: Path) -> None:
        assert "not found" in await agent.read(str(results / "fetch_url" / "nope.txt"))

    async def test_they_cannot_be_changed(self, agent: Agent, results: Path) -> None:
        saved = results / "fetch_url" / "0123456789abcdef.txt"
        saved.write_text("hello\n")
        await agent.read(str(saved))
        await agent.edit(str(saved), "hello", "bye")
        await agent.write(str(saved), "bye")
        assert saved.read_text() == "hello\n"


class TestEditFile:
    async def test_requires_a_prior_read(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("hello world")
        result = await agent.edit("a.txt", "world", "there")
        assert "read_file" in result
        assert (tmp_path / "a.txt").read_text() == "hello world"

    async def test_replaces_a_unique_occurrence(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("hello world")
        await agent.read("a.txt")
        await agent.edit("a.txt", "world", "there")
        assert (tmp_path / "a.txt").read_text() == "hello there"

    async def test_consecutive_edits_need_no_re_read(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("a b")
        await agent.read("a.txt")
        await agent.edit("a.txt", "a", "x")
        await agent.edit("a.txt", "b", "y")
        assert (tmp_path / "a.txt").read_text() == "x y"

    async def test_missing_old_text_changes_nothing(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("hello")
        await agent.read("a.txt")
        assert "not found" in (await agent.edit("a.txt", "absent", "x")).lower()
        assert (tmp_path / "a.txt").read_text() == "hello"

    async def test_ambiguous_old_text_is_refused(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("x x")
        await agent.read("a.txt")
        assert "2 times" in await agent.edit("a.txt", "x", "y")
        assert (tmp_path / "a.txt").read_text() == "x x"

    async def test_replace_all(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("x x")
        await agent.read("a.txt")
        await agent.edit("a.txt", "x", "y", replace_all=True)
        assert (tmp_path / "a.txt").read_text() == "y y"

    async def test_refuses_a_file_modified_since_it_was_read(
        self, agent: Agent, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_text("v1")
        await agent.read("a.txt")
        (tmp_path / "a.txt").write_text("v2 by someone else")
        result = await agent.edit("a.txt", "v2", "v3")
        assert "changed since you last read it" in result
        assert (tmp_path / "a.txt").read_text() == "v2 by someone else"

    async def test_re_reading_allows_the_edit_again(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("v1")
        await agent.read("a.txt")
        (tmp_path / "a.txt").write_text("v2")
        await agent.read("a.txt")
        await agent.edit("a.txt", "v2", "v3")
        assert (tmp_path / "a.txt").read_text() == "v3"

    async def test_partial_read_counts_as_a_read(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("one\ntwo\nthree\n")
        await agent.read("a.txt", offset=3, limit=1)
        await agent.edit("a.txt", "one", "1")
        assert (tmp_path / "a.txt").read_text() == "1\ntwo\nthree\n"

    async def test_deleted_file_is_reported(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("x")
        await agent.read("a.txt")
        (tmp_path / "a.txt").unlink()
        assert "not found" in (await agent.edit("a.txt", "x", "y")).lower()


class TestWriteFile:
    async def test_creates_a_new_file(self, agent: Agent, tmp_path: Path) -> None:
        await agent.write("reports/summary.md", "# Summary\n")
        assert (tmp_path / "reports" / "summary.md").read_text() == "# Summary\n"

    async def test_overwriting_requires_a_prior_read(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("old")
        assert "read_file" in await agent.write("a.txt", "new")
        assert (tmp_path / "a.txt").read_text() == "old"

    async def test_overwrites_a_read_file(self, agent: Agent, tmp_path: Path) -> None:
        (tmp_path / "a.txt").write_text("old")
        await agent.read("a.txt")
        await agent.write("a.txt", "new")
        assert (tmp_path / "a.txt").read_text() == "new"

    async def test_a_written_file_can_be_edited(self, agent: Agent, tmp_path: Path) -> None:
        await agent.write("a.txt", "draft")
        await agent.edit("a.txt", "draft", "final")
        assert (tmp_path / "a.txt").read_text() == "final"

    async def test_refuses_a_file_modified_since_it_was_read(
        self, agent: Agent, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_text("v1")
        await agent.read("a.txt")
        (tmp_path / "a.txt").write_text("v2")
        assert "changed since you last read it" in await agent.write("a.txt", "v3")
        assert (tmp_path / "a.txt").read_text() == "v2"

    async def test_refuses_internal_state(self, agent: Agent) -> None:
        assert "internal" in await agent.write(".opendatasci/x.json", "{}")


class TestTwoAgents:
    async def test_second_writer_must_re_read(self, tmp_path: Path) -> None:
        (tmp_path / "notes.md").write_text("start\n")
        first, second = Agent(tmp_path), Agent(tmp_path)
        await first.read("notes.md")
        await second.read("notes.md")

        await first.edit("notes.md", "start", "first")
        refused = await second.edit("notes.md", "start", "second")

        assert "changed since you last read it" in refused
        assert (tmp_path / "notes.md").read_text() == "first\n"

    async def test_coordination_hint_only_with_agent_messaging(self, tmp_path: Path) -> None:
        for messaging in (False, True):
            (tmp_path / "a.txt").write_text("v1")
            agent = Agent(tmp_path, agent_messaging=messaging)
            await agent.read("a.txt")
            (tmp_path / "a.txt").write_text("v2")
            result = await agent.edit("a.txt", "v2", "v3")
            assert ("list_agents" in result) is messaging
            assert ("message_agent" in result) is messaging


async def _grep(workspace_path: Path | None, pattern: str, **kwargs) -> str:
    args = {"pattern": pattern, "summary": "Searching", "communication": "searching", **kwargs}
    return await GrepTool(workspace_path=workspace_path).ainvoke(args)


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


class TestViewImage:
    @pytest.fixture
    def outputs(self) -> ToolOutputQueue:
        return ToolOutputQueue()

    @pytest.fixture
    def downloads(self, tmp_path: Path) -> Path:
        path = tmp_path / "downloads"
        path.mkdir()
        return path

    @pytest.fixture
    def root(self, tmp_path: Path) -> Path:
        root = tmp_path / "workspace"
        (root / "plots").mkdir(parents=True)
        Image.new("RGB", (40, 20), "red").save(root / "plots" / "residuals.png")
        return root

    @pytest.fixture
    def tool(self, root: Path, downloads: Path, outputs: ToolOutputQueue) -> ViewImageTool:
        return ViewImageTool(
            workspace=DesktopWorkspace(root), tool_outputs=outputs, readable_dirs=(downloads,)
        )

    @staticmethod
    async def _view(tool: ViewImageTool, path: str) -> str:
        result: str = await tool.ainvoke({"path": path, "summary": "s"})
        return result

    async def test_the_model_sees_the_image_after_the_tool_step(
        self, tool: ViewImageTool, outputs: ToolOutputQueue
    ) -> None:
        result = await self._view(tool, "plots/residuals.png")
        assert "next message" in result
        [message] = await outputs.pull()
        assert isinstance(message, ToolOutputMessage)
        text, image = message.content
        assert "plots/residuals.png" in text["text"]
        assert image["type"] == "image"
        assert Image.open(io.BytesIO(base64.b64decode(image["base64"]))).size == (40, 20)

    async def test_views_a_downloaded_image(
        self, tool: ViewImageTool, outputs: ToolOutputQueue, downloads: Path
    ) -> None:
        Image.new("RGB", (4, 4)).save(downloads / "a.png")
        assert "next message" in await self._view(tool, str(downloads / "a.png"))
        assert len(await outputs.pull()) == 1

    @pytest.mark.parametrize(
        ("path", "error"),
        [
            ("missing.png", "not found"),
            ("plots", "is a directory"),
            ("../secret.png", "outside the workspace"),
            (".opendatasci/x.png", "internal"),
            ("data.csv", "execute"),
        ],
    )
    async def test_what_it_cannot_view(
        self,
        tool: ViewImageTool,
        outputs: ToolOutputQueue,
        root: Path,
        path: str,
        error: str,
    ) -> None:
        (root / "data.csv").write_text("x,y")
        Image.new("RGB", (4, 4)).save(root.parent / "secret.png")
        assert error in await self._view(tool, path)
        assert await outputs.pull() == []
