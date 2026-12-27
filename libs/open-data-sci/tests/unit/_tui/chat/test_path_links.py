"""Paths in the agent's messages become links that reveal them in the file manager."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from opendatasci._tui.chat import path_links
from opendatasci._tui.chat.path_links import path_link_parser, reveal_in_file_manager
from opendatasci.entities.operating_systems import OperatingSystem


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "orders.csv").write_text("id\n1\n")
    (tmp_path / "report.md").write_text("# Report\n")
    return tmp_path


def links(markdown: str, root: Path) -> list[tuple[str, str]]:
    """(link text, href) for every link in *markdown*'s first paragraph."""
    children = path_link_parser(root)().parse(markdown)[1].children or []
    found: list[tuple[str, str]] = []
    for i, token in enumerate(children):
        if token.type == "link_open":
            found.append((children[i + 1].content, str(token.attrs["href"])))
    return found


class TestPathLinks:
    def test_a_path_in_backticks_links_to_it(self, workspace: Path) -> None:
        assert links("Saved to `data/orders.csv`.", workspace) == [
            ("data/orders.csv", (workspace / "data" / "orders.csv").as_uri())
        ]

    def test_a_path_in_prose_links_to_it(self, workspace: Path) -> None:
        assert links("Saved to data/orders.csv.", workspace) == [
            ("data/orders.csv", (workspace / "data" / "orders.csv").as_uri())
        ]

    def test_a_file_name_in_prose_links_to_it(self, workspace: Path) -> None:
        assert links("See report.md, then", workspace) == [
            ("report.md", (workspace / "report.md").as_uri())
        ]

    def test_a_file_name_that_looks_like_a_web_address_links_to_the_file(
        self, workspace: Path
    ) -> None:
        # ".md" is also a top-level domain, so linkify would make it http://report.md.
        assert links("`report.md`", workspace)[0][1].startswith("file:")
        assert links("report.md", workspace)[0][1].startswith("file:")

    def test_web_addresses_still_become_links(self, workspace: Path) -> None:
        assert links("See https://example.com today", workspace) == [
            ("https://example.com", "https://example.com")
        ]

    def test_a_directory_links_to_it(self, workspace: Path) -> None:
        assert links("Everything is in `data`.", workspace) == [
            ("data", (workspace / "data").as_uri())
        ]

    def test_a_plain_word_that_names_a_directory_is_left_alone(self, workspace: Path) -> None:
        assert links("Let me look at the data first.", workspace) == []

    def test_an_absolute_path_links_to_it(self, workspace: Path) -> None:
        path = workspace / "report.md"
        assert links(f"Wrote {path} for you.", workspace) == [(str(path), path.as_uri())]

    def test_a_path_that_does_not_exist_is_left_alone(self, workspace: Path) -> None:
        assert links("I'll write `out/summary.csv` and out/plot.png.", workspace) == []

    def test_existing_links_are_left_alone(self, workspace: Path) -> None:
        assert links("[the orders](https://example.com/data/orders.csv)", workspace) == [
            ("the orders", "https://example.com/data/orders.csv")
        ]

    def test_text_around_a_path_is_kept(self, workspace: Path) -> None:
        children = path_link_parser(workspace)().parse("Saved to data/orders.csv.")[1].children
        assert "".join(t.content for t in children or []) == "Saved to data/orders.csv."


class TestRevealInFileManager:
    def _reveal(
        self, path: Path, system: OperatingSystem, *, dbus_ok: bool = True
    ) -> list[list[str]]:
        calls: list[list[str]] = []

        def run(argv: list[str], **_: object) -> MagicMock:
            calls.append(argv)
            return MagicMock(returncode=0 if dbus_ok else 1)

        def popen(argv: list[str], **_: object) -> MagicMock:
            calls.append(argv)
            return MagicMock()

        with (
            patch.object(OperatingSystem, "current", return_value=system),
            patch.object(path_links.subprocess, "run", side_effect=run),
            patch.object(path_links.subprocess, "Popen", side_effect=popen),
        ):
            reveal_in_file_manager(path)
        return calls

    def test_macos_selects_a_file_in_finder(self, workspace: Path) -> None:
        file = workspace / "report.md"
        assert self._reveal(file, OperatingSystem.MACOS) == [["open", "-R", str(file)]]

    def test_macos_opens_a_directory_in_finder(self, workspace: Path) -> None:
        folder = workspace / "data"
        assert self._reveal(folder, OperatingSystem.MACOS) == [
            ["open", "-a", "Finder", str(folder)]
        ]

    def test_windows_selects_a_file_in_explorer(self, workspace: Path) -> None:
        file = workspace / "report.md"
        assert self._reveal(file, OperatingSystem.WINDOWS) == [["explorer", f"/select,{file}"]]

    def test_windows_opens_a_directory_in_explorer(self, workspace: Path) -> None:
        folder = workspace / "data"
        assert self._reveal(folder, OperatingSystem.WINDOWS) == [["explorer", str(folder)]]

    def test_linux_asks_the_file_manager_to_select_a_file(self, workspace: Path) -> None:
        file = workspace / "report.md"
        calls = self._reveal(file, OperatingSystem.LINUX)
        assert len(calls) == 1
        assert calls[0][0] == "dbus-send"
        assert "org.freedesktop.FileManager1.ShowItems" in calls[0]
        assert f"array:string:{file.as_uri()}" in calls[0]

    def test_linux_opens_the_parent_when_the_file_manager_cannot_select(
        self, workspace: Path
    ) -> None:
        file = workspace / "report.md"
        calls = self._reveal(file, OperatingSystem.LINUX, dbus_ok=False)
        assert calls[-1] == ["xdg-open", str(workspace)]

    def test_linux_opens_a_directory(self, workspace: Path) -> None:
        folder = workspace / "data"
        assert self._reveal(folder, OperatingSystem.LINUX) == [["xdg-open", str(folder)]]
