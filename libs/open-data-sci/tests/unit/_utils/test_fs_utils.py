"""Unit tests for opendatasci._utils.fs_utils."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from opendatasci._utils import fs_utils
from opendatasci._utils.fs_utils import (
    _corridor_deny_paths,
    _is_within,
    find_maybe_sensitive_paths,
    new_sandbox_temp_dir,
    new_session_temp_dir,
    opendatasci_temp_dir,
    other_sandboxes_temp_dirs,
    session_temp_dir,
    sessions_temp_dirs,
)


class TestIsWithin:
    def test_same_path_is_within(self) -> None:
        assert _is_within("/home/user/.ssh", "/home/user/.ssh")

    def test_child_path_is_within(self) -> None:
        parent = os.path.join("home", "user", ".ssh")
        child = os.path.join(parent, "id_rsa")
        assert _is_within(parent, child)

    def test_unrelated_path_is_not_within(self) -> None:
        parent = os.path.join("home", "user", ".ssh")
        other = os.path.join("home", "user", ".aws")
        assert not _is_within(parent, other)

    def test_sibling_with_shared_prefix_is_not_within(self) -> None:
        # ".ssh" is a string-prefix of ".ssh-agent" but not a path ancestor of it.
        parent = os.path.join("home", "user", ".ssh")
        sibling = os.path.join("home", "user", ".ssh-agent")
        assert not _is_within(parent, sibling)


class TestCorridorDenyPaths:
    def test_denies_siblings_along_path_to_keep_target(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        keep = root / "a" / "keep"
        keep.mkdir(parents=True)
        (root / "a" / "sibling1").mkdir()
        (root / "sibling2").mkdir()

        denied = _corridor_deny_paths(str(root), [str(keep)])

        assert str(root / "sibling2") in denied
        assert str(root / "a" / "sibling1") in denied
        assert str(keep) not in denied
        assert str(root / "a") not in denied
        assert str(root) not in denied

    def test_keeps_children_of_keep_target_readable(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        keep = root / "keep"
        keep.mkdir(parents=True)
        (keep / "nested").mkdir()
        (root / "sibling").mkdir()

        denied = _corridor_deny_paths(str(root), [str(keep)])

        assert str(keep / "nested") not in denied
        assert str(root / "sibling") in denied

    def test_ignores_keep_paths_outside_root(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        outside = tmp_path / "elsewhere"
        root.mkdir()
        outside.mkdir()
        (root / "child").mkdir()

        denied = _corridor_deny_paths(str(root), [str(outside)])

        # No keep target is under root, so root is denied outright (no need to
        # recurse into its children).
        assert denied == [str(root)]

    def test_multiple_keep_targets_each_get_a_corridor(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        keep_a = root / "a" / "keep"
        keep_b = root / "b" / "keep"
        keep_a.mkdir(parents=True)
        keep_b.mkdir(parents=True)
        (root / "a" / "sibling").mkdir()

        denied = _corridor_deny_paths(str(root), [str(keep_a), str(keep_b)])

        assert str(keep_a) not in denied
        assert str(keep_b) not in denied
        assert str(root / "a" / "sibling") in denied


class TestFindMaybeSensitivePaths:
    @pytest.fixture(autouse=True)
    def _fake_home(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(fs_utils.os.path, "expanduser", lambda p: str(home))
        # Keep the interpreter paths well outside the fake home by default, so
        # every dotdir is denied outright unless a test overrides this.
        monkeypatch.setattr(
            fs_utils,
            "_interpreter_startup_paths",
            lambda: [str(tmp_path / "interpreter")],
        )
        return home

    def test_denies_top_level_dotdirs(self, _fake_home: Path) -> None:
        (_fake_home / ".ssh").mkdir()
        (_fake_home / ".aws").mkdir()

        denied = find_maybe_sensitive_paths()

        assert os.path.realpath(str(_fake_home / ".ssh")) in denied
        assert os.path.realpath(str(_fake_home / ".aws")) in denied

    def test_ignores_non_dotfiles(self, _fake_home: Path) -> None:
        (_fake_home / "projects").mkdir()

        denied = find_maybe_sensitive_paths()

        assert os.path.realpath(str(_fake_home / "projects")) not in denied

    def test_ignores_nested_dotfiles(self, _fake_home: Path) -> None:
        nested = _fake_home / "projects" / ".env"
        nested.parent.mkdir()
        nested.write_text("SECRET=1")

        denied = find_maybe_sensitive_paths()

        assert os.path.realpath(str(nested)) not in denied

    def test_skips_nonexistent_candidates(self, _fake_home: Path) -> None:
        # No dotfiles created, and macOS-only candidates don't exist either.
        assert find_maybe_sensitive_paths() == []

    def test_carves_corridor_when_dotdir_is_interpreter_ancestor(
        self, _fake_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pyenv = _fake_home / ".pyenv"
        interpreter_dir = pyenv / "versions" / "3.11" / "bin"
        interpreter_dir.mkdir(parents=True)
        sibling = pyenv / "versions" / "3.11" / "other"
        sibling.mkdir()
        unrelated_sibling = pyenv / "shims"
        unrelated_sibling.mkdir()

        monkeypatch.setattr(
            fs_utils,
            "_interpreter_startup_paths",
            lambda: [str(interpreter_dir)],
        )

        denied = find_maybe_sensitive_paths()

        # The interpreter directory itself must stay readable...
        assert os.path.realpath(str(interpreter_dir)) not in denied
        # ...but everything else under the dotdir stays denied.
        assert os.path.realpath(str(sibling)) in denied
        assert os.path.realpath(str(unrelated_sibling)) in denied
        # The whole dotdir must not be exempted wholesale.
        assert os.path.realpath(str(pyenv)) not in denied

    def test_unrelated_dotdir_denied_outright_even_with_interpreter_elsewhere(
        self, _fake_home: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (_fake_home / ".ssh").mkdir()
        interpreter_dir = _fake_home.parent / "interpreter"
        interpreter_dir.mkdir()
        monkeypatch.setattr(
            fs_utils,
            "_interpreter_startup_paths",
            lambda: [str(interpreter_dir)],
        )

        denied = find_maybe_sensitive_paths()

        assert os.path.realpath(str(_fake_home / ".ssh")) in denied

    def test_python_env_under_a_dotdir_stays_readable(self, _fake_home: Path) -> None:
        # The desktop Python environment lives in ~/.opendatasci/pyenvs/default.
        env = _fake_home / ".opendatasci" / "pyenvs" / "default"
        (env / "bin").mkdir(parents=True)
        secrets = _fake_home / ".opendatasci" / "secrets"
        secrets.mkdir()

        denied = find_maybe_sensitive_paths(env / "bin" / "python")

        assert not any(fs_utils._is_within(path, str(env.resolve())) for path in denied)
        assert os.path.realpath(str(secrets)) in denied

    def test_the_interpreter_a_python_env_was_created_from_stays_readable(
        self, _fake_home: Path
    ) -> None:
        # uv links the environment's python to a folder that is itself a link:
        # default/bin/python -> cpython-3.12/bin/python3.12, cpython-3.12 -> cpython-3.12.1.
        # The host runs on another interpreter.
        installs = _fake_home / ".local" / "share" / "uv" / "python"
        base = installs / "cpython-3.12.1"
        (base / "bin").mkdir(parents=True)
        (base / "bin" / "python3.12").touch()
        minor = installs / "cpython-3.12"
        minor.symlink_to(base)
        other = installs / "cpython-3.13.0"
        other.mkdir()
        keyrings = _fake_home / ".local" / "share" / "keyrings"
        keyrings.mkdir()
        env_bin = _fake_home / ".opendatasci" / "pyenvs" / "default" / "bin"
        env_bin.mkdir(parents=True)
        (env_bin / "python").symlink_to(minor / "bin" / "python3.12")

        denied = find_maybe_sensitive_paths(env_bin / "python")

        for needed in (env_bin / "python", minor, base / "bin" / "python3.12"):
            assert not any(fs_utils._is_within(path, str(needed)) for path in denied), needed
        assert str(other) in denied
        assert str(keyrings) in denied

    def test_folders_given_as_readable_stay_readable_under_a_dotdir(self, _fake_home: Path) -> None:
        # The sandbox's own caches live in ~/.opendatasci/cache, next to secrets.
        cache = _fake_home / ".opendatasci" / "cache"
        cache.mkdir(parents=True)
        secrets = _fake_home / ".opendatasci" / "secrets"
        secrets.mkdir()

        denied = find_maybe_sensitive_paths(readable=[cache])

        assert not any(fs_utils._is_within(path, str(cache.resolve())) for path in denied)
        assert os.path.realpath(str(secrets)) in denied


class TestSandboxCacheDir:
    def test_is_under_the_users_opendatasci_folder(self) -> None:
        from opendatasci._utils.fs_utils import opendatasci_home_dir, sandbox_cache_dir

        assert sandbox_cache_dir() == opendatasci_home_dir() / "cache"


@pytest.fixture
def system_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    return tmp_path


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


class TestOpendatasciTempDir:
    def test_is_the_users_own(self, system_tmp: Path) -> None:
        path = opendatasci_temp_dir()
        assert path == system_tmp / f"opendatasci-{os.getuid()}"
        assert _mode(path) == 0o700

    def test_a_folder_open_to_others_is_closed(self, system_tmp: Path) -> None:
        (system_tmp / f"opendatasci-{os.getuid()}").mkdir(mode=0o755)
        assert _mode(opendatasci_temp_dir()) == 0o700

    def test_refuses_a_link_planted_by_another_user(self, system_tmp: Path) -> None:
        (system_tmp / "elsewhere").mkdir()
        (system_tmp / f"opendatasci-{os.getuid()}").symlink_to(system_tmp / "elsewhere")
        with pytest.raises(PermissionError):
            opendatasci_temp_dir()


class TestSessionTempDir:
    def test_is_named_after_the_session_and_private(self, system_tmp: Path) -> None:
        path = session_temp_dir("s1")
        assert path == opendatasci_temp_dir() / "sessions" / "s1"
        assert _mode(path) == 0o700
        assert session_temp_dir("s1") == path

    def test_another_process_gets_the_same_folder(self, system_tmp: Path) -> None:
        # So a later process resumes the session where it was saved.
        code = "from opendatasci._utils.fs_utils import session_temp_dir as d; print(d('s'))"
        other = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "TMPDIR": str(system_tmp)},
        ).stdout.strip()
        assert Path(other) == session_temp_dir("s")

    @pytest.mark.parametrize(
        "session_id", ["../../etc", "/etc", "..", ".", "", "a/b", "a b", "a.b"]
    )
    def test_refuses_an_id_that_is_not_a_plain_name(
        self, system_tmp: Path, session_id: str
    ) -> None:
        with pytest.raises(ValueError):
            session_temp_dir(session_id)

    def test_refuses_a_link_planted_by_another_user(self, system_tmp: Path) -> None:
        (system_tmp / "elsewhere").mkdir()
        session_temp_dir("s1").rmdir()
        (opendatasci_temp_dir() / "sessions" / "s1").symlink_to(system_tmp / "elsewhere")
        with pytest.raises(PermissionError):
            session_temp_dir("s1")


class TestSessionsTempDirs:
    def test_every_sessions_folder(self, system_tmp: Path) -> None:
        assert sessions_temp_dirs() == []
        sessions = {session_temp_dir("a"), session_temp_dir("b"), new_session_temp_dir()}
        (opendatasci_temp_dir() / "sessions" / "a-file").write_text("")
        (system_tmp / "opendatasci-fake").mkdir()
        assert set(sessions_temp_dirs()) == sessions


class TestSandboxesTempDirs:
    def test_are_outside_the_users_folder_and_private(self, system_tmp: Path) -> None:
        path = new_sandbox_temp_dir("s")
        assert path.parent == system_tmp
        assert not path.name.startswith("opendatasci")
        assert _mode(path) == 0o700

    def test_those_of_other_sessions(self, system_tmp: Path) -> None:
        new_sandbox_temp_dir("s")
        # A name that starts with the session's is another session's.
        others = {new_sandbox_temp_dir("s-2"), new_sandbox_temp_dir("t"), new_sandbox_temp_dir("t")}
        assert set(other_sandboxes_temp_dirs("s")) == others


class TestAtomicWrite:
    def test_writes_content_creating_parents(self, tmp_path: Path) -> None:
        from opendatasci._utils.fs_utils import atomic_write

        target = tmp_path / "a" / "b.json"
        atomic_write(target, b"data")
        assert target.read_bytes() == b"data"

    def test_new_file_is_private_by_default(self, tmp_path: Path) -> None:
        from opendatasci._utils.fs_utils import atomic_write

        target = tmp_path / "f"
        atomic_write(target, b"x")
        assert target.stat().st_mode & 0o777 == 0o600

    def test_new_file_gets_the_given_mode(self, tmp_path: Path) -> None:
        from opendatasci._utils.fs_utils import atomic_write

        target = tmp_path / "f"
        atomic_write(target, b"x", new_file_mode=0o640)
        assert target.stat().st_mode & 0o777 == 0o640

    def test_replacing_keeps_the_existing_mode(self, tmp_path: Path) -> None:
        from opendatasci._utils.fs_utils import atomic_write

        target = tmp_path / "f"
        target.write_bytes(b"old")
        target.chmod(0o604)
        atomic_write(target, b"new")
        assert target.read_bytes() == b"new"
        assert target.stat().st_mode & 0o777 == 0o604

    def test_leaves_no_temp_file_on_failure(self, tmp_path: Path) -> None:
        from opendatasci._utils.fs_utils import atomic_write

        target = tmp_path / "dir"
        target.mkdir()
        with pytest.raises(OSError):
            atomic_write(target, b"x")  # cannot replace a directory
        assert [p.name for p in tmp_path.iterdir()] == ["dir"]


class TestLocked:
    def test_creates_the_lock_file_and_its_folder(self, tmp_path: Path) -> None:
        from opendatasci._utils.fs_utils import locked

        lock_file = tmp_path / "state" / "x.lock"
        with locked(lock_file):
            assert lock_file.exists()

    def test_excludes_other_holders(self, tmp_path: Path) -> None:
        import fcntl

        from opendatasci._utils.fs_utils import locked

        lock_file = tmp_path / "x.lock"
        with locked(lock_file), open(lock_file) as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
