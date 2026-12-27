"""Unit tests for opendatasci._utils.process_utils and the lock it is used beside."""

import os
import subprocess
import sys
from pathlib import Path

from opendatasci._utils.fs_utils import locked, session_temp_dir
from opendatasci._utils.process_utils import is_running


def test_this_process_is_running() -> None:
    assert is_running(os.getpid())


def test_a_finished_process_is_not_running() -> None:
    process = subprocess.Popen([sys.executable, "-c", ""])
    process.wait()
    assert not is_running(process.pid)


def test_a_lock_can_be_taken_again_once_released(tmp_path: Path) -> None:
    for _ in range(2):
        with locked(tmp_path / "x.lock"):
            pass


def test_a_session_gets_a_temp_folder() -> None:
    folder = session_temp_dir("test-process-utils")
    assert folder.is_dir()
    folder.rmdir()
