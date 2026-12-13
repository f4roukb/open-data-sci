"""Generic OS package-manager detection, reusable by any subsystem that needs
to offer installing missing native dependencies.

Pure and dependency-free by design -- unlike ``opendatasci.sandbox.desktop_sandbox``,
nothing here imports ``sandbox_runtime`` or knows what packages a particular
subsystem needs. See ``accelerator_utils.py`` for the same split applied to
accelerator device discovery: detection lives here, backend-specific glue
(there, bwrap's ``--dev-bind`` injection; for dependency installs, the actual
package names and when to offer installing them) stays with its caller.
"""

import shutil
from pathlib import Path
from typing import Sequence

# Linux package managers this module knows how to drive, in preference order,
# paired with the argv fragment (after the manager name) that performs a
# non-interactive install. apt waits up to 10 minutes for another package
# manager (often automatic updates) to finish, rather than failing at once;
# dnf already waits.
_LINUX_PACKAGE_MANAGERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("apt-get", ("-o", "DPkg::Lock::Timeout=600", "install", "-y")),
    ("dnf", ("install", "-y")),
    ("pacman", ("-S", "--noconfirm")),
)


# Process names of package managers, as the kernel shows them (cut at 15
# characters): while one runs, another can't install.
_PACKAGE_MANAGER_PROCESSES = frozenset(
    {
        "apt",
        "apt-get",
        "aptitude",
        "dpkg",
        "unattended-upgr",  # unattended-upgrade: Debian and Ubuntu's automatic updates
        "dnf",
        "dnf5",
        "yum",
        "rpm",
        "pacman",
        "zypper",
    }
)


def running_package_managers(proc: Path = Path("/proc")) -> list[tuple[int, str]]:
    """``(pid, name)`` of the package managers running now, by pid.

    Empty where there is no ``/proc`` (macOS, Windows).
    """
    running = []
    for entry in proc.glob("[0-9]*"):
        try:
            name = (entry / "comm").read_text().strip()
        except OSError:  # the process exited meanwhile
            continue
        if name in _PACKAGE_MANAGER_PROCESSES:
            running.append((int(entry.name), name))
    return sorted(running)


def find_linux_package_manager() -> str | None:
    """Name of the first supported Linux package manager found on PATH, or ``None``."""
    for manager, _ in _LINUX_PACKAGE_MANAGERS:
        if shutil.which(manager) is not None:
            return manager
    return None


def build_linux_install_command(packages: Sequence[str]) -> list[str] | None:
    """argv to install *packages* via whichever supported package manager is on
    PATH, or ``None`` if none is found.

    Always prefixed with ``sudo`` -- every package manager here requires root,
    unlike Homebrew (see :func:`build_macos_brew_install_command`).
    """
    for manager, install_args in _LINUX_PACKAGE_MANAGERS:
        if shutil.which(manager) is not None:
            return ["sudo", manager, *install_args, *packages]
    return None


def build_macos_brew_install_command(packages: Sequence[str]) -> list[str] | None:
    """argv to install *packages* via Homebrew, or ``None`` if brew isn't installed.

    Never prefixed with ``sudo`` -- Homebrew refuses to run as root.
    """
    if shutil.which("brew") is None:
        return None
    return ["brew", "install", *packages]
