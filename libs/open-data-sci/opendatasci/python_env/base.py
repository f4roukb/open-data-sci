"""Abstract interface for the Python environment sandboxed code runs in."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Sequence
from pathlib import Path


class PythonEnvSetupError(RuntimeError):
    """Creating the environment or installing into it failed."""


# Why code can't run or packages can't be installed yet: only an explicit
# setup builds the environment, as it takes minutes and downloads gigabytes.
NOT_SET_UP_MESSAGE = (
    "The Python environment is not set up. Launch the opendatasci TUI once to set it up, "
    "or call `await python_env.ensure()` first."
)


class BasePythonEnv(ABC):
    """A Python environment that can be created on demand and extended with packages.

    Only deployments that run code on the user's own machine have one; others
    (e.g. a cloud sandbox) bring their own interpreter and pass no environment.
    """

    @property
    @abstractmethod
    def python_executable(self) -> Path:
        """Interpreter that sandboxed code should run with."""

    @abstractmethod
    async def is_ready(self) -> bool:
        """Whether the environment is already set up, so :meth:`ensure` returns at once.

        Only :meth:`ensure` builds the environment; running code and installing
        packages require it to be ready already.
        """

    @abstractmethod
    async def ensure(self, on_output: Callable[[str], None] | None = None) -> None:
        """Create the environment and its base packages if it doesn't exist yet.

        Args:
            on_output: Called with each line the installer prints, to show progress.

        Raises:
            PythonEnvSetupError: The setup failed.
        """

    @abstractmethod
    async def installed_packages(self) -> frozenset[str]:
        """Canonical names of the packages currently installed (empty before creation)."""

    @abstractmethod
    def untrusted_requirements(self, requirements: Sequence[str]) -> list[str]:
        """Those of *requirements* the user must approve before :meth:`install`
        accepts them; the others are for trusted packages.

        Args:
            requirements: E.g. ``["xgboost", "somelib>=2"]``.

        Raises:
            UntrustedRequirementError: One can't be installed, approved or not.
        """

    @abstractmethod
    async def resolve(self, requirements: Sequence[str]) -> dict[str, str]:
        """The packages :meth:`install` would add or change for *requirements*,
        dependencies included: canonical name to exact version. Installs nothing.

        Args:
            requirements: As for :meth:`install`.

        Raises:
            PythonEnvSetupError: The environment is not set up, or no versions fit.
        """

    @abstractmethod
    async def install(self, requirements: Sequence[str], *, approved: Collection[str] = ()) -> str:
        """Install packages. Never builds the environment itself.

        Args:
            requirements: Each is for a trusted package, or approved.
            approved: Those of *requirements* the user approved.

        Returns:
            The installer's output.

        Raises:
            UntrustedRequirementError: A requirement is neither.
            PythonEnvSetupError: The environment is not set up, or the installation failed.
        """
