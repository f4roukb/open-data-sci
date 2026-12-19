"""Unit tests for opendatasci.computer_use.linux: apps from the freedesktop.org
standards, read from a fake set of XDG folders; screenshots through the desktop portal."""

import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from opendatasci.computer_use import App, ComputerUseError, LinuxComputerUseManager

_ENTRY = "[Desktop Entry]\nType=Application\n"


class _Xdg:
    """A user's and the system's XDG folders, under *root*."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.data_home = root / "home" / "share"
        self.system = root / "usr" / "share"
        self.config_home = root / "home" / "config"
        self.system_config = root / "etc" / "xdg"
        for folder in (self.data_home, self.system, self.config_home, self.system_config):
            folder.mkdir(parents=True)
        monkeypatch.setenv("XDG_DATA_HOME", str(self.data_home))
        monkeypatch.setenv("XDG_DATA_DIRS", str(self.system))
        monkeypatch.setenv("XDG_CONFIG_HOME", str(self.config_home))
        monkeypatch.setenv("XDG_CONFIG_DIRS", str(self.system_config))
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "ubuntu:GNOME")
        self.write(
            self.system / "mime" / "globs2", "# comment\n50:application/x-ipynb+json:*.ipynb\n"
        )
        self.write(
            self.system / "mime" / "subclasses",
            "application/x-ipynb+json application/json\napplication/json text/javascript\n",
        )

    @staticmethod
    def write(path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def app(self, desktop_id: str, body: str, *, data_dir: Path | None = None) -> Path:
        """Install an app: *desktop_id*'s ``[Desktop Entry]`` with *body*."""
        path = (data_dir or self.system) / "applications" / desktop_id
        return self.write(path, _ENTRY + body)


@pytest.fixture
def xdg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Xdg:
    return _Xdg(tmp_path / "xdg", monkeypatch)


@pytest.fixture
def notebook(tmp_path: Path) -> Path:
    path = tmp_path / "work" / "churn.ipynb"
    path.parent.mkdir()
    path.write_text("{}")
    return path


def _manager(tmp_path: Path) -> LinuxComputerUseManager:
    return LinuxComputerUseManager(tmp_path / "shots")


async def _ids(tmp_path: Path, path: Path) -> list[str]:
    return [app.id for app in await _manager(tmp_path).list_apps(path)]


class TestListApps:
    async def test_apps_for_the_type_then_its_parents_then_any_app_that_opens_files(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.app("zed.desktop", "Name=Zed\nExec=zed %F\n")
        xdg.app("editor.desktop", "Name=Editor\nExec=editor %U\nMimeType=text/plain;\n")
        xdg.app(
            "jupyter.desktop", "Name=Jupyter\nExec=jupyter %f\nMimeType=application/x-ipynb+json;\n"
        )
        xdg.app("code.desktop", "Name=Code\nExec=code %F\nMimeType=application/x-code-workspace;\n")
        assert await _ids(tmp_path, notebook) == [
            "jupyter.desktop",
            "editor.desktop",
            "code.desktop",
            "zed.desktop",
        ]

    async def test_names_the_apps(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        xdg.app("code.desktop", "Name=Visual Studio Code\nName[fr]=Code\nExec=code %F\n")
        assert await _manager(tmp_path).list_apps(notebook) == [
            App(id="code.desktop", name="Visual Studio Code")
        ]

    @pytest.mark.parametrize(
        "body",
        [
            "Name=Settings\nExec=settings\n",
            "Name=Link\nExec=x %f\nHidden=true\n",
            "Name=Vim\nExec=vim %F\nTerminal=true\nMimeType=text/plain;\n",
            "Name=Gone\nExec=gone %F\nTryExec=/nonexistent/gone\n",
            "Name=Kate\nExec=kate %F\nOnlyShowIn=KDE;\nMimeType=text/plain;\n",
            "Name=Gedit\nExec=gedit %F\nNotShowIn=GNOME;\nMimeType=text/plain;\n",
            "Name=Handler\nExec=handler %u\nMimeType=x-scheme-handler/handler;\n",
            "Name=Helper\nExec=helper %f\nNoDisplay=true\n",
            "Name=No command\nMimeType=text/plain;\n",
        ],
        ids=[
            "no-files",
            "hidden",
            "terminal",
            "try-exec-missing",
            "only-show-in-another-desktop",
            "not-show-in-this-desktop",
            "url-handler",
            "not-displayed",
            "no-exec",
        ],
    )
    async def test_leaves_out_apps_that_cannot_open_it_here(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path, body: str
    ) -> None:
        xdg.app("app.desktop", body)
        assert await _ids(tmp_path, notebook) == []

    async def test_leaves_out_what_is_not_an_app(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.write(
            xdg.system / "applications" / "site.desktop",
            "[Desktop Entry]\nType=Link\nName=Site\nURL=https://example.com\n",
        )
        assert await _ids(tmp_path, notebook) == []

    async def test_keeps_a_hidden_app_registered_for_the_type(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.app(
            "helper.desktop", "Name=Helper\nExec=helper %f\nNoDisplay=true\nMimeType=text/plain;\n"
        )
        assert await _ids(tmp_path, notebook) == ["helper.desktop"]

    async def test_an_app_shown_in_this_desktop(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.app("files.desktop", "Name=Files\nExec=files %U\nOnlyShowIn=GNOME;Unity;\n")
        assert await _ids(tmp_path, notebook) == ["files.desktop"]

    async def test_an_installed_try_exec(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        xdg.app("sh.desktop", "Name=Sh\nExec=sh %f\nTryExec=sh\n")
        assert await _ids(tmp_path, notebook) == ["sh.desktop"]

    async def test_the_users_apps_replace_the_systems(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.app("code.desktop", "Name=Code\nExec=code %F\n")
        xdg.app("code.desktop", "Name=My Code\nExec=code --mine %F\n", data_dir=xdg.data_home)
        assert [app.name for app in await _manager(tmp_path).list_apps(notebook)] == ["My Code"]

    async def test_an_app_in_a_subfolder_is_named_after_it(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.app("kde/kate.desktop", "Name=Kate\nExec=kate %F\n")
        assert await _ids(tmp_path, notebook) == ["kde-kate.desktop"]

    async def test_skips_an_unreadable_entry(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.write(xdg.system / "applications" / "bad.desktop", "").write_bytes(b"\xff\xfe\x00")
        xdg.app("code.desktop", "Name=Code\nExec=code %F\n")
        assert await _ids(tmp_path, notebook) == ["code.desktop"]


class TestFileTypes:
    async def test_matches_file_names_whatever_their_case(self, xdg: _Xdg, tmp_path: Path) -> None:
        xdg.app("jupyter.desktop", "Name=Jupyter\nExec=j %f\nMimeType=application/x-ipynb+json;\n")
        path = xdg.write(tmp_path / "CHURN.IPYNB", "{}")
        assert await _ids(tmp_path, path) == ["jupyter.desktop"]

    async def test_the_heaviest_then_longest_pattern_wins(self, xdg: _Xdg, tmp_path: Path) -> None:
        xdg.write(
            xdg.system / "mime" / "globs2",
            "50:application/gzip:*.gz\n50:application/x-tar-gz:*.tar.gz\n"
            "40:text/x-light:*.tar.gz\n60:text/csv:*.csv\n10:text/x-other:*.csv\n",
        )
        xdg.app("tar.desktop", "Name=Tar\nExec=t %f\nMimeType=application/x-tar-gz;\n")
        xdg.app("gzip.desktop", "Name=Gzip\nExec=g %f\nMimeType=application/gzip;\n")
        xdg.app("csv.desktop", "Name=Csv\nExec=c %f\nMimeType=text/csv;\n")
        xdg.app("other.desktop", "Name=Other\nExec=o %f\nMimeType=text/x-other;\n")
        archive = xdg.write(tmp_path / "a.tar.gz", "x")
        table = xdg.write(tmp_path / "a.csv", "x")
        assert (await _ids(tmp_path, archive))[0] == "tar.desktop"
        assert (await _ids(tmp_path, table))[0] == "csv.desktop"

    async def test_case_sensitive_patterns(self, xdg: _Xdg, tmp_path: Path) -> None:
        xdg.write(xdg.system / "mime" / "globs2", "50:text/x-c++src:*.C:cs\n")
        xdg.app("cpp.desktop", "Name=Cpp\nExec=c\nMimeType=text/x-c++src;\n")
        assert await _ids(tmp_path, xdg.write(tmp_path / "a.C", "x")) == ["cpp.desktop"]
        assert await _ids(tmp_path, xdg.write(tmp_path / "b.c", "x")) == []

    async def test_text_types_are_plain_text(self, xdg: _Xdg, tmp_path: Path) -> None:
        xdg.write(xdg.system / "mime" / "globs2", "50:text/csv:*.csv\n")
        xdg.app("editor.desktop", "Name=Editor\nExec=e %f\nMimeType=text/plain;\n")
        assert await _ids(tmp_path, xdg.write(tmp_path / "a.csv", "a,b")) == ["editor.desktop"]

    async def test_an_unknown_text_file_is_plain_text(self, xdg: _Xdg, tmp_path: Path) -> None:
        xdg.app("editor.desktop", "Name=Editor\nExec=e %f\nMimeType=text/plain;\n")
        assert await _ids(tmp_path, xdg.write(tmp_path / "Makefile", "all:\n")) == [
            "editor.desktop"
        ]

    async def test_an_unknown_binary_file_is_not(self, xdg: _Xdg, tmp_path: Path) -> None:
        xdg.app("editor.desktop", "Name=Editor\nExec=e\nMimeType=text/plain;\n")
        binary = tmp_path / "blob"
        binary.write_bytes(b"\x00\x01\x02")
        assert await _ids(tmp_path, binary) == []

    async def test_a_folder(self, xdg: _Xdg, tmp_path: Path) -> None:
        xdg.app("files.desktop", "Name=Files\nExec=files %U\nMimeType=inode/directory;\n")
        xdg.app("code.desktop", "Name=Code\nExec=code %F\n")
        assert await _ids(tmp_path, tmp_path) == ["files.desktop", "code.desktop"]


class TestDefaultApp:
    @pytest.fixture(autouse=True)
    def _apps(self, xdg: _Xdg) -> None:
        xdg.app("editor.desktop", "Name=Editor\nExec=editor %U\nMimeType=text/plain;\n")
        xdg.app("code.desktop", "Name=Code\nExec=code %F\n")

    async def _default(self, tmp_path: Path, path: Path) -> list[str]:
        apps = await _manager(tmp_path).list_apps(path)
        return [app.id for app in apps if app.is_default]

    async def test_none_without_a_default(self, tmp_path: Path, notebook: Path) -> None:
        assert await self._default(tmp_path, notebook) == []

    async def test_the_users_default_comes_first(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.write(
            xdg.config_home / "mimeapps.list",
            "[Added Associations]\napplication/json=editor.desktop;\n"
            "[Default Applications]\napplication/json=missing.desktop;code.desktop;\n",
        )
        apps = await _manager(tmp_path).list_apps(notebook)
        assert apps[0] == App(id="code.desktop", name="Code", is_default=True)
        assert [app.id for app in apps] == ["code.desktop", "editor.desktop"]

    async def test_the_desktops_own_list_comes_before_the_common_one(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.write(
            xdg.config_home / "mimeapps.list",
            "[Default Applications]\napplication/x-ipynb+json=editor.desktop\n",
        )
        xdg.write(
            xdg.config_home / "gnome-mimeapps.list",
            "[Default Applications]\napplication/x-ipynb+json=code.desktop\n",
        )
        assert await self._default(tmp_path, notebook) == ["code.desktop"]

    async def test_the_users_settings_come_before_the_systems(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.write(
            xdg.system / "applications" / "mimeapps.list",
            "[Default Applications]\napplication/x-ipynb+json=editor.desktop\n",
        )
        xdg.write(
            xdg.system_config / "mimeapps.list",
            "[Default Applications]\napplication/x-ipynb+json=code.desktop\n",
        )
        assert await self._default(tmp_path, notebook) == ["code.desktop"]

    async def test_the_types_own_default_before_its_parents(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.write(
            xdg.config_home / "mimeapps.list",
            "[Default Applications]\ntext/plain=editor.desktop\n",
        )
        xdg.write(
            xdg.system / "applications" / "defaults.list",
            "[Default Applications]\napplication/x-ipynb+json=code.desktop\n",
        )
        assert await self._default(tmp_path, notebook) == ["code.desktop"]

    async def test_a_parent_types_default(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        xdg.write(
            xdg.config_home / "mimeapps.list",
            "[Default Applications]\ntext/plain=editor.desktop\n",
        )
        assert await self._default(tmp_path, notebook) == ["editor.desktop"]


class TestOpen:
    async def _launch(self, xdg: _Xdg, tmp_path: Path, path: Path, body: str) -> Any:
        xdg.app("app.desktop", "Name=App\n" + body)
        with patch(
            "opendatasci.computer_use.linux.asyncio.create_subprocess_exec", new=AsyncMock()
        ) as spawn:
            await _manager(tmp_path).open_file(path, "app.desktop")
        spawn.assert_awaited_once()
        return spawn.await_args

    async def _argv(self, xdg: _Xdg, tmp_path: Path, path: Path, body: str) -> list[str]:
        return list((await self._launch(xdg, tmp_path, path, body)).args)

    async def test_runs_the_apps_command_on_the_file(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        assert await self._argv(xdg, tmp_path, notebook, "Exec=/usr/share/code/code %F\n") == [
            "/usr/share/code/code",
            str(notebook),
        ]

    @pytest.mark.parametrize("code", ["%f", "%F", "%u", "%U"])
    async def test_every_file_field_code(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path, code: str
    ) -> None:
        argv = await self._argv(xdg, tmp_path, notebook, f"Exec=app {code}\n")
        assert argv == ["app", str(notebook)]

    async def test_quoted_arguments(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        argv = await self._argv(xdg, tmp_path, notebook, 'Exec="/opt/My App/app" --file=%f\n')
        assert argv == ["/opt/My App/app", f"--file={notebook}"]

    async def test_escaped_characters(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        argv = await self._argv(
            xdg, tmp_path, notebook, 'Exec="/opt/a\\\\\\\\b" "say \\\\"hi\\\\"" %f\n'
        )
        assert argv == ["/opt/a\\b", 'say "hi"', str(notebook)]

    async def test_the_file_is_added_when_the_command_has_no_place_for_it(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        assert await self._argv(
            xdg, tmp_path, notebook, "Exec=app --new-window\nMimeType=application/x-ipynb+json;\n"
        ) == [
            "app",
            "--new-window",
            str(notebook),
        ]

    async def test_the_other_field_codes(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        argv = await self._argv(
            xdg,
            tmp_path,
            notebook,
            "Icon=app-icon\nExec=app %i --title %c --entry %k %d 100%% %U\n",
        )
        entry = xdg.system / "applications" / "app.desktop"
        assert argv == [
            "app",
            "--icon",
            "app-icon",
            "--title",
            "App",
            "--entry",
            str(entry),
            "100%",
            str(notebook),
        ]

    async def test_no_icon_argument_without_an_icon(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        assert await self._argv(xdg, tmp_path, notebook, "Exec=app %i %f\n") == [
            "app",
            str(notebook),
        ]

    async def test_a_flatpak_app(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        argv = await self._argv(
            xdg,
            tmp_path,
            notebook,
            "Exec=/usr/bin/flatpak run --file-forwarding com.example.App @@ %F @@\n",
        )
        assert argv == [
            "/usr/bin/flatpak",
            "run",
            "--file-forwarding",
            "com.example.App",
            "@@",
            str(notebook),
            "@@",
        ]

    async def test_the_app_runs_on_its_own(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        call = await self._launch(xdg, tmp_path, notebook, "Exec=app %f\n")
        assert call.kwargs["start_new_session"] is True
        for stream in ("stdin", "stdout", "stderr"):
            assert call.kwargs[stream] == subprocess.DEVNULL
        assert call.kwargs["cwd"] is None

    async def test_in_the_apps_working_folder(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        call = await self._launch(xdg, tmp_path, notebook, f"Exec=app %f\nPath={tmp_path}\n")
        assert call.kwargs["cwd"] == tmp_path

    async def test_an_app_that_does_not_start(
        self, xdg: _Xdg, tmp_path: Path, notebook: Path
    ) -> None:
        xdg.app("app.desktop", "Name=App\nExec=/nonexistent/app %f\n")
        with pytest.raises(ComputerUseError, match="App"):
            await _manager(tmp_path).open_file(notebook, "app.desktop")

    async def test_a_malformed_command(self, xdg: _Xdg, tmp_path: Path, notebook: Path) -> None:
        xdg.app("app.desktop", 'Name=App\nExec="app %f\n')
        with pytest.raises(ComputerUseError, match="App"):
            await _manager(tmp_path).open_file(notebook, "app.desktop")


class TestScreenshots:
    async def test_no_windows_to_list(self, tmp_path: Path) -> None:
        with pytest.raises(ComputerUseError):
            await _manager(tmp_path).list_windows()

    async def test_moves_the_portals_screenshot_into_the_screenshots_folder(
        self, tmp_path: Path
    ) -> None:
        shot = tmp_path / "Pictures" / "Screenshot from now.png"
        shot.parent.mkdir()
        shot.write_bytes(b"png")
        with patch(
            "opendatasci.computer_use._portal.portal_screenshot",
            new=AsyncMock(return_value=shot.as_uri()),
        ):
            path = await _manager(tmp_path).take_screenshot()
        assert path.parent == tmp_path / "shots"
        assert path.read_bytes() == b"png"
        assert not shot.exists()

    async def test_a_screenshot_that_is_not_a_file(self, tmp_path: Path) -> None:
        with (
            patch(
                "opendatasci.computer_use._portal.portal_screenshot",
                new=AsyncMock(return_value="https://example.com/a.png"),
            ),
            pytest.raises(ComputerUseError),
        ):
            await _manager(tmp_path).take_screenshot()
