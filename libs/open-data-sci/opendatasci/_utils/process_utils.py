"""Checking on other processes, on every platform."""

import os
import sys

if sys.platform == "win32":
    import ctypes

    _SYNCHRONIZE = 0x00100000
    _WAIT_TIMEOUT = 0x102
    _ERROR_ACCESS_DENIED = 5

    def is_running(pid: int) -> bool:
        """Whether process *pid* is running."""
        # Not os.kill(pid, 0), which sends Ctrl+C on Windows.
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
        if not handle:
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            waited: int = kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0)
            return waited == _WAIT_TIMEOUT
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))

else:

    def is_running(pid: int) -> bool:
        """Whether process *pid* is running."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
