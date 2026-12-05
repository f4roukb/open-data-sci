"""Abstract interface for the Python environment sandboxed code runs in."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence


class EnvironmentSetupError(RuntimeError):
    """Creating the environment or installing into it failed."""


class BaseEnvironment(ABC):
    """A Python environment that can be created on demand and extended with packages.

    Only deployments that run code on the user's own machine have one; others
    (e.g. a cloud sandbox) bring their own interpreter and pass no environment.
    """

    @property
    @abstractmethod
    def python_executable(self) -> Path:
        """Interpreter that sandboxed code should run with."""

    @abstractmethod
    async def ensure(self) -> None:
        """Create the environment and its base packages if it doesn't exist yet."""

    @abstractmethod
    async def install(self, requirements: Sequence[str]) -> str:
        """Install trusted *requirements* and return the installer's output.

        Raises:
            UntrustedRequirementError: A requirement is not an allowed package.
            EnvironmentSetupError: The installation failed.
        """
