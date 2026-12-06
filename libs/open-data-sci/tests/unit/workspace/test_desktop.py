"""Unit tests for opendatasci.workspace (DesktopWorkspace file access)."""

import asyncio
import multiprocessing
import os
from pathlib import Path

import pytest

from opendatasci.workspace import WorkspaceConflictError
from opendatasci.workspace.desktop import DesktopWorkspace


@pytest.fixture
def workspace(tmp_path: Path) -> DesktopWorkspace:
    return DesktopWorkspace(tmp_path)


class TestConstruction:
    def test_directory_is_the_workspace(self, tmp_path: Path) -> None:
        assert DesktopWorkspace(tmp_path).get_reference() == str(tmp_path.resolve())

    def test_is_a_directory_on_this_machine(self, tmp_path: Path) -> None:
        assert DesktopWorkspace(tmp_path).local_directory == tmp_path.resolve()

    def test_file_selects_its_parent(self, tmp_path: Path) -> None:
        (tmp_path / "data.csv").write_text("a\n")
        assert DesktopWorkspace(tmp_path / "data.csv").get_reference() == str(tmp_path.resolve())

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            DesktopWorkspace(tmp_path / "missing")


class TestReadFile:
    async def test_returns_content_and_version(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_bytes(b"hello")
        file = await workspace.read_file("a.txt")
        assert file.content == b"hello"
        assert file.version

    async def test_version_tracks_content(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_bytes(b"one")
        first = (await workspace.read_file("a.txt")).version
        assert (await workspace.read_file("a.txt")).version == first
        (tmp_path / "a.txt").write_bytes(b"two")
        assert (await workspace.read_file("a.txt")).version != first

    async def test_absolute_path_inside_workspace(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_bytes(b"x")
        assert (await workspace.read_file(str(tmp_path / "a.txt"))).content == b"x"

    async def test_missing_file_raises(self, workspace: DesktopWorkspace) -> None:
        with pytest.raises(FileNotFoundError):
            await workspace.read_file("missing.txt")

    async def test_directory_raises(self, workspace: DesktopWorkspace, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        with pytest.raises(IsADirectoryError):
            await workspace.read_file("sub")

    @pytest.mark.parametrize("path", ["../outside.txt", "/etc/hostname", "sub/../../x"])
    async def test_paths_outside_the_workspace_are_refused(
        self, workspace: DesktopWorkspace, path: str
    ) -> None:
        with pytest.raises(PermissionError):
            await workspace.read_file(path)

    async def test_internal_state_directory_is_refused(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / ".opendatasci").mkdir()
        (tmp_path / ".opendatasci" / "session.json").write_text("{}")
        with pytest.raises(PermissionError):
            await workspace.read_file(".opendatasci/session.json")


class TestGetVersion:
    async def test_file_version_matches_read_file(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.csv").write_text("x\n1\n")
        assert await workspace.get_version("a.csv") == (await workspace.read_file("a.csv")).version

    async def test_directory_version_tracks_its_files(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "parts").mkdir()
        (tmp_path / "parts" / "1.csv").write_text("a")
        first = await workspace.get_version("parts")
        assert await workspace.get_version("parts") == first
        (tmp_path / "parts" / "2.csv").write_text("b")
        assert await workspace.get_version("parts") != first

    async def test_directory_and_file_versions_differ(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "d").mkdir()
        (tmp_path / "d" / "f").write_text("same")
        (tmp_path / "f").write_text("same")
        assert await workspace.get_version("d") != await workspace.get_version("f")

    async def test_missing_path(self, workspace: DesktopWorkspace) -> None:
        with pytest.raises(FileNotFoundError):
            await workspace.get_version("missing.csv")

    async def test_refuses_paths_outside_the_workspace(self, workspace: DesktopWorkspace) -> None:
        with pytest.raises(PermissionError):
            await workspace.get_version("../x")


class TestWriteFile:
    async def test_creates_a_new_file(self, workspace: DesktopWorkspace, tmp_path: Path) -> None:
        version = await workspace.write_file("new.txt", b"data", expected_version=None)
        assert (tmp_path / "new.txt").read_bytes() == b"data"
        assert version == (await workspace.read_file("new.txt")).version

    async def test_creates_parent_directories(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        await workspace.write_file("a/b/c.txt", b"x", expected_version=None)
        assert (tmp_path / "a" / "b" / "c.txt").read_bytes() == b"x"

    async def test_create_refuses_an_existing_file(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_bytes(b"old")
        with pytest.raises(WorkspaceConflictError):
            await workspace.write_file("a.txt", b"new", expected_version=None)
        assert (tmp_path / "a.txt").read_bytes() == b"old"

    async def test_overwrites_at_the_expected_version(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_bytes(b"old")
        version = (await workspace.read_file("a.txt")).version
        await workspace.write_file("a.txt", b"new", expected_version=version)
        assert (tmp_path / "a.txt").read_bytes() == b"new"

    async def test_refuses_a_stale_version(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_bytes(b"old")
        version = (await workspace.read_file("a.txt")).version
        (tmp_path / "a.txt").write_bytes(b"changed by someone else")
        with pytest.raises(WorkspaceConflictError):
            await workspace.write_file("a.txt", b"new", expected_version=version)
        assert (tmp_path / "a.txt").read_bytes() == b"changed by someone else"

    async def test_refuses_an_expected_version_for_a_deleted_file(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        (tmp_path / "a.txt").write_bytes(b"old")
        version = (await workspace.read_file("a.txt")).version
        (tmp_path / "a.txt").unlink()
        with pytest.raises(WorkspaceConflictError):
            await workspace.write_file("a.txt", b"new", expected_version=version)

    async def test_keeps_the_file_mode(self, workspace: DesktopWorkspace, tmp_path: Path) -> None:
        (tmp_path / "run.sh").write_bytes(b"echo hi")
        (tmp_path / "run.sh").chmod(0o755)
        version = (await workspace.read_file("run.sh")).version
        await workspace.write_file("run.sh", b"echo bye", expected_version=version)
        assert (tmp_path / "run.sh").stat().st_mode & 0o777 == 0o755

    async def test_leaves_no_temporary_files(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        await workspace.write_file("a.txt", b"x", expected_version=None)
        assert sorted(p.name for p in tmp_path.iterdir() if p.name != ".opendatasci") == ["a.txt"]

    @pytest.mark.parametrize(
        "path",
        [
            "../outside.txt",
            ".opendatasci/session.json",
            ".opendatasci/skills/../session.json",
            ".opendatasci/skills",
        ],
    )
    async def test_refuses_paths_it_cannot_read(
        self, workspace: DesktopWorkspace, path: str
    ) -> None:
        with pytest.raises(PermissionError):
            await workspace.write_file(path, b"x", expected_version=None)


class TestWorkspaceSkills:
    """The agent may author skills in ``.opendatasci/skills/``, the rest of ``.opendatasci/`` stays internal."""

    async def test_skill_files_can_be_written_and_read(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        path = ".opendatasci/skills/churn/SKILL.md"
        version = await workspace.write_file(
            path, b"---\nname: churn\n---\n", expected_version=None
        )
        assert (tmp_path / path).read_bytes() == b"---\nname: churn\n---\n"
        assert (await workspace.read_file(path)).version == version

    async def test_written_skill_is_found_by_the_desktop_skill_store(
        self, workspace: DesktopWorkspace, tmp_path: Path
    ) -> None:
        from opendatasci.skills.desktop_store import DesktopSkillStore

        skill_md = b"---\nname: churn\ndescription: Churn analysis playbook.\n---\nSteps.\n"
        await workspace.write_file(
            ".opendatasci/skills/churn/SKILL.md", skill_md, expected_version=None
        )
        store = DesktopSkillStore([tmp_path / ".opendatasci" / "skills"])
        assert "churn" in await store.list_skills()


def _increment(workspace_dir: str, times: int) -> None:
    """Read-modify-write a counter, retrying on conflicts like an agent would."""

    async def run() -> None:
        workspace = DesktopWorkspace(workspace_dir)
        for _ in range(times):
            while True:
                file = await workspace.read_file("counter.txt")
                value = int(file.content) + 1
                try:
                    await workspace.write_file(
                        "counter.txt", str(value).encode(), expected_version=file.version
                    )
                    break
                except WorkspaceConflictError:
                    continue

    asyncio.run(run())


class TestConcurrentWriters:
    def test_conditional_writes_lose_no_update_across_processes(self, tmp_path: Path) -> None:
        (tmp_path / "counter.txt").write_text("0")
        context = multiprocessing.get_context("spawn")
        workers = [context.Process(target=_increment, args=(str(tmp_path), 25)) for _ in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=60)
            assert worker.exitcode == 0
        assert (tmp_path / "counter.txt").read_text() == "100"
        assert sorted(os.listdir(tmp_path)) == [".opendatasci", "counter.txt"]
