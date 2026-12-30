"""Dataset context tools and profiling code generation.

Exposes:
- ``build_profile_code(path)``                   – sandbox-ready profiling snippet generator.
- ``create_read_dataset_info_tools(store)``       – load persistent dataset info.
- ``create_profile_dataset_tools(store, sandbox)`` – profile a dataset and cache the card.
- ``create_update_dataset_info_tools(store)``     – record findings about a dataset.
"""

from pathlib import Path
from typing import Any, ClassVar, override

from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel

from opendatasci._utils.text_utils import unquoted
from opendatasci.context.base import BaseContextStore
from opendatasci.sandbox.base import BaseStatelessSandbox
from opendatasci.tools.base import OpenDataSciBaseTool

# Read, not imported: it needs pandas, which only the agent's environment has.
_PROFILER = Path(__file__).parent / "_dataset_profiler.py"
_PROFILE_SKIP = "__PROFILE_SKIP__"


def build_profile_code(path: str) -> str:
    """Return a self-contained Python snippet that profiles the dataset at *path*.

    It sets ``result`` to the Markdown profile card, or, when there can't be one,
    to ``__PROFILE_SKIP__<reason>``, so that the caller tells the agent why without
    saving it as a card.

    Args:
        path: The dataset file's absolute path, whatever the sandbox's working directory.
    """
    return f"{_PROFILER.read_text(encoding='utf-8')}\n\nresult = profile({path!r})\n"


# ---------------------------------------------------------------------------
# LangChain tools
# ---------------------------------------------------------------------------


class ReadDatasetInfoTool(OpenDataSciBaseTool):
    """Load all accumulated knowledge about a dataset — profile card and agent notes."""

    class CallArgs(BaseModel):
        path: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "read_dataset_info"
    name: str = TOOL_NAME
    description: str = """\
Load all accumulated knowledge about a dataset — profile card and agent notes.

Returns a Markdown string with two sections:
- ``# DATASET PROFILING`` — auto-generated profile card (shape, dtypes, null rates,
  numeric summary, top categoricals).
- ``# DATASET NOTES`` — cumulative agent notes from all prior sessions. Primary source
  of institutional knowledge; read carefully before exploring.

A ``> **Status:**`` line under a heading flags content that is deprecated, stale,
or reviewed by a person — trust human-reviewed content over your own guesses, and
re-check stale or deprecated content before relying on it.

# When to use this tool
- Always, before writing any code that reads or processes a dataset.
- Even if you profiled the dataset earlier in the session — notes may have been
  updated by ``update_dataset_info`` since then.

Args:
    path:          Absolute or relative path to the dataset file or directory.
    summary:       3-4 word status label (e.g. "Reading train.csv info").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Let me read existing notes about the dataset.").\
"""
    args_schema: type[BaseModel] = CallArgs

    context_store: BaseContextStore | None

    @override
    async def _arun(
        self, path: str, summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        if self.context_store is None:
            raise ToolException("Error: No workspace path available.")
        try:
            return await self.context_store.read_dataset_info(path)
        except FileNotFoundError as exc:
            raise ToolException(f"Error: {exc}") from exc
        except Exception as exc:
            raise ToolException(f"Error loading dataset info: {type(exc).__name__}: {exc}") from exc


class ProfileDatasetTool(OpenDataSciBaseTool):
    """Auto-profile a dataset and return its card (shape, dtypes, null rates, distributions)."""

    class CallArgs(BaseModel):
        path: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "profile_dataset"
    name: str = TOOL_NAME
    description: str = """\
Auto-profile a dataset and return its card (shape, dtypes, null rates, distributions).

Profiles are cached — subsequent calls return the existing card without re-scanning.
The card covers: shape, dtypes, null rates, numeric summary, top categoricals,
data-quality flags, and inferred schema; for each sheet of an Excel file, and with
how to read a delimited text file (separator, decimal mark, encoding).

# When to use this tool
- Once per new dataset, before exploring it.
- When ``read_dataset_info`` returns an empty or stale profile for a dataset.

# When NOT to use this tool
- When a profile was already returned by ``read_dataset_info`` this session — it is current.

Args:
    path:          Absolute or relative path to the dataset file or directory.
    summary:       3-4 word status label (e.g. "Profiling train.csv").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "Before any modelling, let me profile the dataset to understand its structure.").\
"""
    args_schema: type[BaseModel] = CallArgs

    context_store: BaseContextStore | None
    sandbox: BaseStatelessSandbox

    @override
    async def _arun(
        self, path: str, summary: str, communication: str | None = None, **kwargs: Any
    ) -> str:
        if self.context_store is None:
            raise ToolException("Error: No workspace path available.")
        try:
            resolved, hash_hex, existing = await self.context_store.get_profile_info(path)
            if existing is not None:
                return existing
            result = await self.sandbox.execute_python(build_profile_code(resolved))
            if not result.success:
                raise ToolException(f"Profiling failed: {result.error}")
            if result.output is None:
                raise ToolException("Profiling produced no output — the dataset may be empty.")
            content = unquoted(str(result.output))
            if content.startswith(_PROFILE_SKIP):
                raise ToolException(content.removeprefix(_PROFILE_SKIP))
            await self.context_store.save_dataset_profile(resolved, hash_hex, content)
            return content
        except ToolException:
            raise
        except FileNotFoundError as exc:
            raise ToolException(f"Error: {exc}") from exc
        except Exception as exc:
            raise ToolException(f"Error profiling dataset: {type(exc).__name__}: {exc}") from exc


class UpdateDatasetInfoTool(OpenDataSciBaseTool):
    """Persist findings, observations, and decisions for a dataset across sessions."""

    class CallArgs(BaseModel):
        path: str
        update: str
        summary: str
        communication: str | None = None
        merge: bool = False

    TOOL_NAME: ClassVar[str] = "update_dataset_info"
    name: str = TOOL_NAME
    description: str = """\
Persist findings, observations, and decisions for a dataset across sessions.

This is how knowledge carries forward — everything written here is surfaced
automatically next session via ``read_dataset_info``. Skipping means the
next session starts blind to the new knowledge and context about you've gathered
about the data and tasks you've tackled around it.

# When to use this tool
- After every turn that touches a dataset: findings, quality issues, surprises,
    failed approaches, user decisions, and hypotheses to revisit.
- Err on the side of capturing more — even minor or confirmatory findings.

Args:
    path:          Absolute or relative path to the dataset file or directory.
    update:        Markdown content to write or append. Make it structured.
    summary:       3-4 word status label (e.g. "Saving dataset notes").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "That settles the date format; let me save it for future sessions.").
    merge:         ``True`` to append to existing notes (default);
                   ``False`` to overwrite all prior notes.\
"""
    args_schema: type[BaseModel] = CallArgs

    context_store: BaseContextStore | None

    @override
    async def _arun(
        self,
        path: str,
        update: str,
        summary: str,
        communication: str | None = None,
        merge: bool = False,
        **kwargs: Any,
    ) -> str:
        if self.context_store is None:
            raise ToolException("Error: No workspace path available.")
        try:
            return await self.context_store.update_dataset_info(path, update, merge=merge)
        except FileNotFoundError as exc:
            raise ToolException(f"Error: {exc}") from exc
        except Exception as exc:
            raise ToolException(
                f"Error updating dataset info: {type(exc).__name__}: {exc}"
            ) from exc


def create_read_dataset_info_tools(context_store: BaseContextStore | None) -> list[BaseTool]:
    """Return the ``read_dataset_info`` tool bound to *context_store*."""
    return [ReadDatasetInfoTool(context_store=context_store)]


def create_profile_dataset_tools(
    context_store: BaseContextStore | None, sandbox: BaseStatelessSandbox
) -> list[BaseTool]:
    """Return the ``profile_dataset`` tool bound to *context_store* and *sandbox*."""
    return [ProfileDatasetTool(context_store=context_store, sandbox=sandbox)]


def create_update_dataset_info_tools(context_store: BaseContextStore | None) -> list[BaseTool]:
    """Return the ``update_dataset_info`` tool bound to *context_store*."""
    return [UpdateDatasetInfoTool(context_store=context_store)]
