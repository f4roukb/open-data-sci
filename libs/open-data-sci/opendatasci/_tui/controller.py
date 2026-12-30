"""CLIController — application state and event routing for the OpenDataSci TUI.

Concerns deliberately kept here:
  - Lifecycle (boot, close)
  - Input routing (on_input_changed, on_submit)
  - Slash-command dispatch
  - Choice-prompt state machine
  - Action methods (clear, compact, show_help, stop, ls_workspace)
  - The /config (alias /settings), /models config panel (open_config_panel + _apply_config_changes)

Everything else has been extracted into focused sibling modules:
  - adapter.py — UIAdapter + handle ABCs
  - chat/      — the chat screen: widgets, streaming presenter, pending-message
                 queue, @file-refs, tab-completion, tool-display metadata, and
                 the SLASH_COMMANDS registry
  - config/    — pure-logic data model behind /config (alias /settings), /models
                 and the onboarding/secrets schema (no Textual)
  - screens/   — the ModalScreens: ConfigScreen, and the first-launch
                 StartupWizardScreen and SetupScreen
  - style/     — theme palettes + styles.tcss
"""

import asyncio
import difflib
import logging
import string
from collections import defaultdict
from contextlib import AsyncExitStack
from pathlib import Path
from typing import AsyncIterator, Mapping
from uuid import UUID

from pydantic import ValidationError
from rich.markup import escape as escape_markup

from opendatasci._tui import tips as _tips
from opendatasci._tui.adapter import (
    INPUT_PLACEHOLDER,
    PendingMessageHandle,
    SubmitAction,
    TurnStatusHandle,
    UIAdapter,
)
from opendatasci._tui.chat.commands import (
    format_help_message,
    format_missing_api_key_message,
)
from opendatasci._tui.chat.completion import CompletionState
from opendatasci._tui.chat.file_refs import (
    PasteAttachment,
    _build_agent_query,
    _build_user_display,
    _parse_file_refs,
    _split_existing_file_refs,
)
from opendatasci._tui.chat.message_queue import PendingMessage, PendingMessageQueue
from opendatasci._tui.chat.presenter import _TurnPresenter, apply_usage_event
from opendatasci._tui.config.config_tree import (
    CREDENTIAL_FIELDS,
    TOOL_FIELD_PREFIX,
    build_config_tree,
    coerce_value,
)
from opendatasci._tui.config.config_tree import initial_values as build_initial_values
from opendatasci._tui.config.onboarding import has_other_auth
from opendatasci._tui.config.secrets import save_secret_values
from opendatasci._tui.config.settings import save_settings_values
from opendatasci._tui.service import OpenDataSciTuiService
from opendatasci._tui.style import theme as _theme
from opendatasci._tui.style.theme import active as theme
from opendatasci.agents.agents import Invocation
from opendatasci.agents.agents_factory import create_desktop_agent
from opendatasci.agents.desktop_sessions import (
    DesktopConversation,
    list_desktop_conversations,
)
from opendatasci.configs import DESKTOP_SETTINGS, OpenDataSciConfig
from opendatasci.entities.mcp import MCPServerSpec
from opendatasci.entities.providers import PROVIDER_SPECS
from opendatasci.integrations.desktop import load_global_mcp_servers, save_global_mcp_servers
from opendatasci.memory.messages import MessageOrigin
from opendatasci.streaming import AgentStreamEvent, BaseAgentStreamEvent
from opendatasci.streaming.events import (
    ApprovalRequiredEvent,
    ErrorEvent,
    InputRequiredEvent,
    ReasoningEvent,
    ResponseEvent,
    SubagentEvent,
    TaskDoneEvent,
    TokenEvent,
    ToolCallEvent,
    ToolCommunicationEvent,
    ToolResultEvent,
    UsageEvent,
)
from opendatasci.tasks.base import BackgroundTaskStatus, BackgroundTaskUpdate, merge_task_updates

logger = logging.getLogger(__name__)

# The resume query sent to the agent when the user cancels a choice prompt —
# a real (if synthetic) turn of conversation, not a control-flow sentinel.
_CHOICE_CANCELLED_QUERY = "cancel"

# Skill folders are workspace-specific, so /config applies them to the
# current session only and never persists them globally.
_SESSION_ONLY_FIELDS = frozenset({"skills_directory"})

# How often the header's "running background tasks" line refreshes.
_BACKGROUND_STATUS_POLL_SECONDS = 2

# What the agent is doing as a new turn starts, by where its messages come from.
_NEW_TURN_ACTIVITY = {
    MessageOrigin.USER: "Thinking",
    MessageOrigin.TASK: "Following up on background work",
    MessageOrigin.AGENT: "Reading a message from another agent",
}
_AGENT_MESSAGES_POLL_SECONDS = 1
# Sends what follows it once the agent has given its final answer.
_WHEN_DONE = "/when-done"
_AGENT_RUNNING = "Agent is running — stop it first."
# How long stopping the agent waits for its turn to end, so the UI never hangs.
_STOP_TIMEOUT_SECONDS = 1.5

_RESUME_PREVIEW_LENGTH = 80


def _format_conversations(conversations: list[DesktopConversation]) -> str:
    """The /resume list: each conversation's start and when it last changed."""
    if not conversations:
        return "No earlier conversations in this workspace."
    lines = ["Conversations you can carry on:\n"]
    for number, conversation in enumerate(conversations, start=1):
        preview = " ".join(conversation.first_message.split()) or "(compacted)"
        if len(preview) > _RESUME_PREVIEW_LENGTH:
            preview = preview[: _RESUME_PREVIEW_LENGTH - 1] + "…"
        when = conversation.updated_at.astimezone().strftime("%Y-%m-%d %H:%M")
        lines.append(f"{number}. {preview} — {when}")
    lines.append("\nType `/resume 1` to carry on the first one.")
    return "\n".join(lines)


def _coerce_config_values(
    raw_changes: Mapping[str, object],
) -> tuple[dict[str, object], str | None]:
    """Coerce staged string values into the types ``OpenDataSciConfig`` expects.

    An empty string clears an optional field, which the config itself wouldn't
    understand (see ``config_tree.FIELD_KINDS``).  Values that aren't strings (YAML
    already typed them) are kept as-is.  Invalid values are left out of the
    returned dict; the error string describes the first of them.
    """
    config_changes: dict[str, object] = {}
    error: str | None = None
    for field_name, raw in raw_changes.items():
        if not isinstance(raw, str):
            config_changes[field_name] = raw
            continue
        try:
            config_changes[field_name] = coerce_value(field_name, raw)
        except ValueError as exc:
            if error is None:
                error = f"Invalid value for {field_name}: {raw!r} ({exc})"
    return config_changes, error


def _flat_name(loc: tuple[int | str, ...]) -> str:
    """The flat name of the setting that the error location *loc* is about."""
    if loc[0] == "desktop" and len(loc) > 1:
        return next((k for k, field in DESKTOP_SETTINGS.items() if field == loc[1]), "desktop")
    return str(loc[0])


def _in_sections(changes: Mapping[str, object]) -> dict[str, object]:
    """*changes* with the desktop settings, flat in the app's files and panels, in
    their section."""
    desktop = {DESKTOP_SETTINGS[k]: v for k, v in changes.items() if k in DESKTOP_SETTINGS}
    others = {k: v for k, v in changes.items() if k not in DESKTOP_SETTINGS}
    return {**others, "desktop": desktop} if desktop else others


def updated_config(
    config: OpenDataSciConfig, raw_changes: Mapping[str, object]
) -> tuple[OpenDataSciConfig, str | None]:
    """*config* with the staged or saved *raw_changes*.  Invalid values are left
    out; the error string describes the first of them."""
    changes, error = _coerce_config_values(raw_changes)
    while True:
        try:
            return config.updated(_in_sections(changes)), error
        except ValidationError as exc:
            invalid = {_flat_name(e["loc"]): e["msg"] for e in exc.errors() if e["loc"]}
            rejected = [name for name in changes if name in invalid]
            if not rejected:
                raise
            if error is None:
                error = f"Invalid value for {rejected[0]}: {invalid[rejected[0]]}"
            changes = {k: v for k, v in changes.items() if k not in rejected}


class CLIController:
    """Owns application state and all non-Textual business logic for the TUI."""

    def __init__(
        self,
        ui: UIAdapter,
        workspace_path: str,
        datasci_config: OpenDataSciConfig,
        session_id: str,
        completion: CompletionState | None = None,
        show_tool_calls: bool = False,
    ) -> None:
        self._ui = ui
        # Show each tool call's status line, not just its communication (/config > Display).
        self._show_tool_calls = show_tool_calls
        self._workspace_path = workspace_path
        self._base_config = datasci_config
        self._session_id = session_id
        self._workspace_root: Path | None = None  # the agent's workspace, once booted
        self._service: OpenDataSciTuiService | None = None
        self._boot_failed: bool = False
        self._exit_stack: AsyncExitStack = AsyncExitStack()
        self._awaiting_choice: bool = False
        self._awaiting_approval: bool = False
        # What the tools waiting for the user are doing, by tool call id.
        self._paused_steps: dict[str, str] = {}
        self._pending_choices: list[str] = []
        self._other_choice_label: str | None = None
        self._awaiting_custom_choice_input: bool = False
        self._input = ""  # what is in the input box
        self._draft = ""  # what was in it when the agent asked its question
        self._active_turn_status: TurnStatusHandle | None = None
        self._agent_running: bool = False
        self._turn_task: asyncio.Task[None] | None = None
        self._pending_queue = PendingMessageQueue()
        # Whether the last turn ended with the agent's final answer: /when-done
        # messages wait for it.
        self._answered = False
        self._pending_handles: dict[int, PendingMessageHandle] = {}
        # What watches the agent while it is idle: see _start_watchers.
        self._watchers: list[asyncio.Task[None]] = []
        self._last_background_status: str = ""
        self._cfg: OpenDataSciConfig | None = None
        self._down_mcp_servers: set[str] = set()  # those the user was told about
        self._completion = completion if completion is not None else CompletionState()
        self._paste_attachment: PasteAttachment | None = None

    @property
    def base_config(self) -> OpenDataSciConfig:
        return self._base_config

    @property
    def provider(self) -> str:
        return self._base_config.provider

    @property
    def model(self) -> str:
        return self._base_config.model

    @property
    def agent_running(self) -> bool:
        """True while an agent turn is streaming."""
        return self._agent_running

    @property
    def has_paste_attachment(self) -> bool:
        """True when a multi-line paste is pending in the attachment bar."""
        return self._paste_attachment is not None

    # ── Completion state suppression ──────────────────────────────────────────
    # Used by app.py around programmatic input-value updates (e.g. history
    # navigation) that must not be misread as a new completion trigger.

    @property
    def is_suppressing_input_change(self) -> bool:
        return self._completion.is_suppressing_input_change

    def suppress_next_input_change(self) -> None:
        self._completion.suppress_next_input_change()

    def cancel_input_change_suppression(self) -> None:
        self._completion.cancel_input_change_suppression()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def close(self) -> None:
        """Stop the running turn, which is then saved, and close the agent."""
        self._stop_watchers()
        await self._cancel_turn()
        await self._exit_stack.aclose()

    def _start_watchers(self) -> None:
        """Watch the current agent for what starts a turn or changes the header
        while it is idle: its background tasks and other agents' messages."""
        self._stop_watchers()
        self._watchers = [
            asyncio.create_task(self._watch_background_tasks()),
            asyncio.create_task(self._poll_background_task_status()),
            asyncio.create_task(self._watch_agent_messages()),
        ]

    def _stop_watchers(self) -> None:
        for watcher in self._watchers:
            watcher.cancel()
        self._watchers = []

    def apply_config_updates(self, values: dict[str, str]) -> None:
        """Merge onboarding-collected *values* into the base config before boot."""
        self._base_config, error = updated_config(self._base_config, values)
        if error is not None:
            logger.warning("Dropping invalid onboarding config value: %s", error)

    def set_deep_learning(self, enabled: bool) -> None:
        """Record the user's deep-learning choice (made in the environment setup step)."""
        self._base_config = self._base_config.updated({"desktop": {"deep_learning": enabled}})

    def _agent_mcp_servers(self, global_servers: list[MCPServerSpec]) -> list[MCPServerSpec]:
        """The --config file's MCP servers, then *global_servers* (``mcp.json``'s).

        A server in both, by URL or command, is ``mcp.json``'s: that is the one
        /config edits.
        """
        known = {server.identity for server in global_servers}
        from_file = [s for s in self._base_config.desktop.mcp_servers if s.identity not in known]
        return [*from_file, *global_servers]

    # ── Boot ──────────────────────────────────────────────────────────────────

    async def boot(self) -> None:
        ui = self._ui
        getting_ready = ui.add_activity("Getting ready")

        try:
            await self._open_session(self._base_config, load_global_mcp_servers(), self._session_id)
        except FileNotFoundError:
            hint = self._did_you_mean(self._workspace_path)
            await self._fail_boot(
                ui,
                f"File not found: `{escape_markup(self._workspace_path)}`\n\n"
                f"Check the path and try again.{hint}",
            )
        except PermissionError:
            await self._fail_boot(ui, f"Permission denied: `{escape_markup(self._workspace_path)}`")
        except ValueError as exc:
            await self._fail_boot(ui, f"Provider error: {exc}")
        except Exception as exc:
            await self._fail_boot(ui, f"Failed to load: {exc}")
        finally:
            getting_ready.dismiss()
        await self.send_queued()

    async def _fail_boot(self, ui: UIAdapter, msg_text: str) -> None:
        self._boot_failed = True
        self._clear_pending_queue()
        msg = ui.add_message("agent", "")
        await msg.set_content(msg_text)
        await msg.finish()

    @staticmethod
    def _did_you_mean(workspace_path: str) -> str:
        """Return a 'Did you mean …?' hint if a close filename exists in the same dir."""
        p = Path(workspace_path)
        try:
            siblings = [child.name for child in p.parent.iterdir()]
        except OSError:
            return ""
        close = difflib.get_close_matches(p.name, siblings, n=1, cutoff=0.6)
        if close:
            return f"\n\nDid you mean `{p.parent / close[0]}`?"
        return ""

    # ── Input change ──────────────────────────────────────────────────────────

    def on_input_changed(self, value: str) -> bool:
        """Handle input text change.

        Returns ``True`` when the change was a programmatic tab-completion
        update (caller should skip further processing).
        """
        self._input = value.strip()
        return self._completion.on_input_changed(value, self._ui)

    # ── Tab completion ────────────────────────────────────────────────────────

    @property
    def has_completion_matches(self) -> bool:
        """True when the completion popup currently has items to navigate."""
        return self._completion.has_matches

    def cycle_completion(self, current_value: str, direction: int) -> bool:
        """Cycle completion selection up/down while the popup is visible."""
        return self._completion.cycle(current_value, direction=direction, ui=self._ui)

    def hide_completion(self) -> None:
        self._completion.hide(self._ui)

    def accept_completion(self) -> bool:
        """Close the popup on Enter without submitting. True if it was showing."""
        return self._completion.try_accept(self._ui)

    # ── Paste attachment ──────────────────────────────────────────────────────

    def on_paste(self, text: str) -> None:
        """Store a multi-line paste as an attachment and show the pill in the UI."""
        self._paste_attachment = PasteAttachment(text)
        self._ui.show_attachment(self._paste_attachment.display_label)

    def clear_paste_attachment(self) -> None:
        """Discard the current paste attachment (Esc handler) and hide the bar."""
        if self._paste_attachment is not None:
            self._paste_attachment = None
            self._ui.hide_attachment()

    # ── Submit ────────────────────────────────────────────────────────────────

    async def on_submit(self, raw: str) -> tuple[SubmitAction, str]:
        """Handle input submission.

        Returns ``(action, payload)`` where *action* is one of:
        - ``SubmitAction.RUN``  — caller should run the agent with *payload* as the query
        - ``SubmitAction.RESUME_INPUT`` — caller should resume with *payload* as the answer
        - ``SubmitAction.COMPACT`` — caller should compact, *payload* being what to keep
        - ``SubmitAction.QUIT`` — caller should exit
        - ``SubmitAction.NONE`` — action handled internally, nothing more to do
        """
        self.hide_completion()

        # Always capture and clear the paste attachment at the start of
        # submission so it is never accidentally carried into the next turn.
        attachment = self._paste_attachment
        self._paste_attachment = None
        self._ui.hide_attachment()

        # /when-done text waits for the agent's final answer, so it can be queued
        # even while the agent asks the user something.
        when_done = raw.split(maxsplit=1)[:1] == [_WHEN_DONE]
        if when_done:
            raw = raw[len(_WHEN_DONE) :].strip()
            if not raw and attachment is None:
                await self._ui.add_message(
                    "agent",
                    "Say what the agent should do once it has answered, e.g. "
                    "`/when-done now write the report`.",
                ).finish()
                return SubmitAction.NONE, ""

        # A message the user was writing when the question came isn't its answer.
        is_draft = bool(self._draft) and raw.startswith(self._draft) and not raw.startswith("/")
        self._input = self._draft = ""

        if self._awaiting_choice and not when_done and not is_draft:
            if not raw:
                return SubmitAction.NONE, ""
            if raw.split()[0] in {"/exit", "/clear"}:
                self._exit_choice_mode()
                return await self._handle_slash(raw)
            answer = await self._handle_user_choice(raw)
            if answer is not None:
                return SubmitAction.RESUME_INPUT, answer
            return SubmitAction.NONE, ""

        if self._awaiting_approval and raw.startswith("/") and not when_done:
            # The decision is made in the approval prompt widget (↑/↓ + Enter);
            # until then, messages are queued and the only command is quitting.
            return (SubmitAction.QUIT if raw.split()[0] == "/exit" else SubmitAction.NONE), ""

        if not raw and attachment is None:
            return SubmitAction.NONE, ""

        if raw.startswith("/") and not when_done:
            return await self._handle_slash(raw)

        if self._service is None and self._boot_failed:
            await self._ui.add_message(
                "agent",
                "Startup failed, so queries can't run in this session. "
                "Fix the problem shown above and restart the app "
                "(type `/exit` to quit).",
            ).finish()
            return SubmitAction.NONE, ""

        clean_text, refs = _parse_file_refs(raw)
        valid_refs, missing_refs = _split_existing_file_refs(refs)
        for ref in missing_refs:
            await self._ui.add_message(
                "agent",
                f"File not found: {escape_markup(ref._path)} "
                '(put quotes around a name with spaces: @"my file.csv")',
            ).finish()

        if refs and not clean_text and not valid_refs and attachment is None:
            return SubmitAction.NONE, ""

        display = _build_user_display(clean_text, valid_refs) if refs else escape_markup(raw)
        agent_query = _build_agent_query(clean_text, valid_refs)

        if attachment is not None:
            display = attachment.pill_markup + ("\n" + display if display else "")
            agent_query = (agent_query + "\n\n" if agent_query else "") + attachment.xml_tag

        if when_done:
            display = f"{_WHEN_DONE} {display}"
        starting = self._service is None
        if starting or self._agent_running or self._awaiting_choice or self._awaiting_approval:
            self._enqueue_pending(agent_query, display, when_done=when_done)
            return SubmitAction.NONE, ""

        self._ui.add_message("user", display)
        return SubmitAction.RUN, agent_query

    def _enqueue_pending(self, agent_query: str, display: str, *, when_done: bool = False) -> None:
        """Queue *agent_query* for when the agent is free (or, *when_done*, has
        answered), pinned in the UI as pending."""
        message = self._pending_queue.enqueue(agent_query, display, when_done=when_done)
        self._pending_handles[message.id] = self._ui.add_pending_message(display)

    # ── Agent run ─────────────────────────────────────────────────────────────

    async def run_agent(self, query: str | list[Invocation]) -> None:
        """Run *query* as a new turn, then keep draining the pending-message queue.

        Once a turn finishes, every message queued in the meantime is sent
        together as a single new turn, as long as the turn didn't end on a
        choice prompt (which requires the user's input before anything else
        can proceed).
        """
        assert self._service is not None
        await self._run_new_turn(
            query if isinstance(query, list) else [Invocation.from_text(query)]
        )
        await self._drain_loop()

    async def resume_with_input(self, answer: str) -> None:
        """Resume a pending question/choice prompt with *answer*, then drain the pending queue."""
        assert self._service is not None
        await self._run_turn(self._service.resume_with_input(answer))
        await self._drain_loop()

    async def resume_with_approval(self, approved: bool) -> None:
        """Resolve a pending approval prompt with the user's Yes/No decision, then drain the pending queue."""
        self._awaiting_approval = False
        self._ui.set_input_placeholder(INPUT_PLACEHOLDER)
        assert self._service is not None
        # Approvals are asked in the order of the calls.
        step = next(iter(self._paused_steps.values()), "Running")
        await self._run_turn(
            self._service.resume_with_approval(approved), activity=step if approved else "Thinking"
        )
        await self._drain_loop()

    async def _drain_task_updates_batch(self) -> list[Invocation]:
        """Drain the task manager's own buffer and tag each record for the model.

        Non-blocking, and may return ``[]`` — e.g. if the agent's own mid-turn
        draining already picked up everything since the last
        ``has_task_updates()``/``listen_task_updates()`` check.
        """
        assert self._service is not None
        updates = await self._service.task_manager.pull_task_updates()
        if not updates:
            return []
        grouped: dict[UUID, list[BackgroundTaskUpdate]] = defaultdict(list)
        for update in updates:
            grouped[update.task_id].append(update)
        return [
            Invocation(
                content=(msg := merge_task_updates(group)).content,
                created_at=msg.created_at,
                origin=MessageOrigin.TASK,
            )
            for group in grouped.values()
        ]

    async def send_queued(self) -> None:
        """Send the messages the user queued, if any, now that the agent is free."""
        if self._pending_queue.has_ready():
            await self._drain_loop()

    async def _pull_queued_messages(self) -> list[Invocation]:
        """The messages the user queued while the agent works, which takes them
        between two steps; not the ``/when-done`` ones."""
        return self._take_pending(self._pending_queue.drain_ready())

    async def _drain_loop(self) -> None:
        """Keep starting new turns until nothing is left to send or a prompt opens.

        Sends, in this order: the user's queued messages, then any
        task-manager content and messages from other agents the agent hasn't
        picked up yet (so none of them waits for an unrelated future event),
        then, once the agent has given its final answer, the next
        ``/when-done`` message.
        """
        assert self._service is not None
        while not (
            self._awaiting_choice
            or self._awaiting_approval
            or await self._service.is_user_input_required()
        ):
            batch = await self._next_batch()
            if not batch:
                return
            await self._run_new_turn(batch)

    async def _next_batch(self) -> list[Invocation]:
        """The messages for the next turn (see ``_drain_loop``), or ``[]``."""
        assert self._service is not None
        if self._pending_queue.has_ready():
            return self._take_pending(self._pending_queue.drain_ready())
        if await self._service.task_manager.has_task_updates():
            batch = await self._drain_task_updates_batch()
            if batch:
                return batch
        batch = await self._drain_agent_messages_batch()
        if batch:
            return batch
        message = self._pending_queue.pop_when_done() if self._answered else None
        return self._take_pending([message]) if message is not None else []

    async def _drain_agent_messages_batch(self) -> list[Invocation]:
        """Drain messages from other agents in the workspace, tagged for the model."""
        assert self._service is not None
        manager = self._service.cross_session_manager
        if manager is None or not await manager.has_messages():
            return []
        return [
            Invocation.from_text(
                message.for_recipient(), origin=MessageOrigin.AGENT, created_at=message.sent_at
            )
            for message in await manager.receive()
        ]

    async def _deliver_agent_messages_if_idle(self) -> None:
        """Start a turn for messages from other agents, if the agent is idle.

        A running agent picks messages up itself between tool calls, and one
        waiting on the user's answer must not be interrupted.
        """
        assert self._service is not None
        if self._agent_running or await self._service.is_user_input_required():
            return
        batch = await self._drain_agent_messages_batch()
        if batch:
            await self._run_unprompted_turn(batch)

    async def _run_unprompted_turn(self, batch: list[Invocation]) -> None:
        """Run a turn the user didn't start, in its own task: stopping the turn
        must not cancel the watcher that calls this."""
        [result] = await asyncio.gather(self.run_agent(batch), return_exceptions=True)
        if isinstance(result, Exception):
            raise result

    async def _watch_agent_messages(self) -> None:
        """Check for messages from other agents every second, for the session's lifetime."""
        while True:
            await asyncio.sleep(_AGENT_MESSAGES_POLL_SECONDS)
            await self._deliver_agent_messages_if_idle()

    async def _watch_background_tasks(self) -> None:
        """Proactively start a turn when a background task finishes while the agent is idle.

        Runs for the lifetime of the session (started in ``boot``, cancelled
        in ``close``). ``listen_task_updates`` blocks until the next terminal
        task, so this stays idle between completions rather than polling.

        The raw completion is never shown as a chat message. This drains the
        task manager's own content buffer and feeds it to the agent as a new
        turn — the agent no longer drains this on its own at turn start, so
        an idle agent relies on this watcher to surface a finished task
        instead of waiting on the next unrelated user message.
        """
        assert self._service is not None
        async for _event in self._service.task_manager.listen_task_updates():
            if self._agent_running or await self._service.is_user_input_required():
                continue
            batch = await self._drain_task_updates_batch()
            if not batch:
                continue
            await self._run_unprompted_turn(batch)

    async def _poll_background_task_status(self) -> None:
        """Refresh the header's "running background tasks" line every few seconds.

        Purely a status display of already-in-memory state — not the
        completion-delivery mechanism (``_watch_background_tasks`` is). Only
        touches the UI when the description actually changed, so an idle
        session (the common case) doesn't re-render the header every couple
        of seconds for no visible difference.
        """
        assert self._service is not None
        while True:
            await asyncio.sleep(_BACKGROUND_STATUS_POLL_SECONDS)
            records = await self._service.task_manager.list_tasks()
            running = [r for r in records if r.status == BackgroundTaskStatus.RUNNING]
            summaries = "; ".join(r.summary for r in running)
            description = f"{len(running)} running: {summaries}" if running else ""
            if description == self._last_background_status:
                continue
            self._last_background_status = description
            self._ui.set_background_tasks(description)

    def _take_pending(self, messages: list[PendingMessage]) -> list[Invocation]:
        """Show queued *messages* as sent, in the order they arrived, and return
        them for the agent."""
        batch: list[Invocation] = []
        for message in messages:
            handle = self._pending_handles.pop(message.id, None)
            if handle is not None:
                handle.remove()
            self._ui.add_message("user", message.display)
            batch.append(
                Invocation.from_text(
                    message.content,
                    origin=MessageOrigin.USER,
                    created_at=message.created_at,
                )
            )
        return batch

    async def _run_new_turn(self, batch: list[Invocation]) -> None:
        """Run a turn for *batch*, saying what it is about if not the user's messages."""
        assert self._service is not None
        self._paused_steps = {}
        await self._run_turn(
            self._service.astream(batch), activity=_NEW_TURN_ACTIVITY[batch[0].origin]
        )

    async def _run_turn(
        self, stream: AsyncIterator[AgentStreamEvent], *, activity: str = "Thinking"
    ) -> None:
        """Show *stream*, a turn or the rest of one; *activity* is what the agent
        is doing as it starts."""
        self._agent_running = True
        if self._active_turn_status is None:
            self._active_turn_status = self._ui.add_turn_status_bar()
        else:
            self._active_turn_status.resume()
        self._turn_task = asyncio.current_task()
        self._answered = False
        presenter = _TurnPresenter(
            self._ui,
            show_tool_calls=self._show_tool_calls,
            activity=activity,
            running=self._paused_steps,
        )
        self._paused_steps = {}
        try:
            async for event in stream:
                self._notify_mcp_changes()
                if not isinstance(event, BaseAgentStreamEvent):
                    logger.warning("agent stream yielded unexpected type %r; skipping", type(event))
                    continue
                await self._dispatch_stream_event(event, presenter)
                if isinstance(event, (ResponseEvent, ErrorEvent)):
                    self._answered = isinstance(event, ResponseEvent)
                    break
        except Exception as exc:
            await presenter.handle_exception(exc)
        finally:
            self._agent_running = False
            self._turn_task = None
            await presenter.cleanup()
            if self._awaiting_choice or self._awaiting_approval:
                self._paused_steps = presenter.running
                if self._active_turn_status is not None:
                    self._active_turn_status.wait_for_user()
            else:
                self._ui.set_input_placeholder(INPUT_PLACEHOLDER)
                if self._active_turn_status is not None:
                    self._active_turn_status.stop()
                    self._active_turn_status = None

    async def _dispatch_stream_event(
        self, event: BaseAgentStreamEvent, presenter: _TurnPresenter
    ) -> None:
        """Route a single stream event to the appropriate presenter handler."""
        if isinstance(event, ReasoningEvent):
            presenter.handle_reasoning(event)
        elif isinstance(event, TokenEvent):
            await presenter.handle_token(event)
        elif isinstance(event, ToolCommunicationEvent):
            presenter.handle_tool_communication(event)
        elif isinstance(event, ToolCallEvent):
            await presenter.handle_tool_call(event)
        elif isinstance(event, TaskDoneEvent):
            presenter.handle_task_done(event)
        elif isinstance(event, SubagentEvent):
            presenter.handle_subagent_event(event)
        elif isinstance(event, ToolResultEvent):
            presenter.handle_tool_result(event)
        elif isinstance(event, UsageEvent):
            apply_usage_event(event, self._active_turn_status)
        elif isinstance(event, InputRequiredEvent):
            await self._show_choice_prompt(event.content, list(event.choices))
        elif isinstance(event, ApprovalRequiredEvent):
            self._show_approval_prompt(event)
        elif isinstance(event, ResponseEvent):
            presenter.handle_response(event)
        elif isinstance(event, ErrorEvent):
            await presenter.handle_error(event)

    # ── Choice handling ───────────────────────────────────────────────────────

    async def _show_choice_prompt(self, question: str, choices: list[str]) -> None:
        labels = string.ascii_uppercase[: len(choices)]
        other_label = (
            string.ascii_uppercase[len(choices)]
            if len(choices) < len(string.ascii_uppercase)
            else None
        )
        lines = [
            f"[bold {theme['text_primary']}]{escape_markup(question)}"
            f"[/bold {theme['text_primary']}]\n"
        ]
        for label, choice_text in zip(labels, choices):
            lines.append(
                f"  [bold {theme['warning']}]{label}[/bold {theme['warning']}]  "
                f"{escape_markup(choice_text)}"
            )
        if other_label is not None:
            lines.append(
                f"  [dim {theme['text_secondary']}]{other_label}"
                f"[/dim {theme['text_secondary']}]  "
                f"[dim {theme['text_secondary']}]Other (type your answer below)"
                f"[/dim {theme['text_secondary']}]"
            )
        await self._ui.add_message("question", "\n".join(lines)).finish()
        self._pending_choices = list(choices)
        self._other_choice_label = other_label
        self._awaiting_custom_choice_input = False
        self._awaiting_choice = True
        self._draft = self._input
        prompt_labels = ", ".join(labels)
        if other_label is not None:
            self._ui.set_input_placeholder(
                f"Enter {prompt_labels}, {other_label}, type your answer, or press Esc to cancel…"
            )
        else:
            self._ui.set_input_placeholder(
                "Enter a choice, type your answer, or press Esc to cancel…"
            )
        self._ui.add_input_class("awaiting-choice")

    @property
    def awaiting_choice(self) -> bool:
        return self._awaiting_choice

    def _exit_choice_mode(self) -> None:
        self._awaiting_choice = False
        self._pending_choices = []
        self._other_choice_label = None
        self._awaiting_custom_choice_input = False
        self._ui.set_input_placeholder(INPUT_PLACEHOLDER)
        self._ui.remove_input_class("awaiting-choice")

    async def cancel_choice(self) -> str | None:
        """Exit choice mode and return the resume input to send to the agent.

        Returns ``_CHOICE_CANCELLED_QUERY`` when a choice was active (caller
        must pass this to ``run_agent``), or ``None`` when there was nothing
        to cancel.
        """
        if not self._awaiting_choice:
            return None
        self._exit_choice_mode()
        await self._ui.add_message("agent", "Choice cancelled.").finish()
        return _CHOICE_CANCELLED_QUERY

    async def _handle_user_choice(self, raw: str) -> str | None:
        raw_stripped = raw.strip()
        upper = raw_stripped.upper()
        if (
            self._other_choice_label is not None
            and not self._awaiting_custom_choice_input
            and upper == self._other_choice_label
        ):
            self._awaiting_custom_choice_input = True
            self._other_choice_label = None
            await self._ui.add_message("agent", "Type your answer and press Enter.").finish()
            self._ui.set_input_placeholder("Type your answer and press Enter…")
            return None

        pending_choices = list(self._pending_choices)
        self._exit_choice_mode()

        choice_map = {
            label: idx for idx, label in enumerate(string.ascii_uppercase[: len(pending_choices)])
        }
        answer = (
            pending_choices[choice_map[upper]]
            if upper in choice_map and choice_map[upper] < len(pending_choices)
            else raw_stripped
        )

        await self._ui.add_message("user", escape_markup(raw)).finish()
        return answer

    # ── Approval handling ─────────────────────────────────────────────────────

    @property
    def awaiting_approval(self) -> bool:
        return self._awaiting_approval

    def _show_approval_prompt(self, event: ApprovalRequiredEvent) -> None:
        self._ui.show_approval_prompt(event.command, event.description, event.heads_up)
        self._awaiting_approval = True
        self._ui.set_input_placeholder("↑/↓ to select Yes or No, Enter to confirm, Esc to decline…")

    # ── Slash command dispatch ────────────────────────────────────────────────

    async def _handle_slash(self, raw: str) -> tuple[SubmitAction, str]:
        """Dispatch a slash command. Returns what is left to the caller (see ``on_submit``).

        Only the first whitespace-separated token is matched, so trailing
        text ("/help x") doesn't turn a valid command into an unknown one.
        """
        cmd = raw.split()[0] if raw.split() else raw
        if cmd == "/exit":
            return SubmitAction.QUIT, ""
        elif cmd == "/clear":
            await self.clear_conv()
        elif cmd == "/compact":
            if self._agent_running:
                await self._ui.add_message("agent", _AGENT_RUNNING).finish()
            elif self._service is not None:
                return SubmitAction.COMPACT, raw[len(cmd) :].strip()
        elif cmd == "/resume":
            await self.resume(raw[len(cmd) :].strip())
        elif cmd == "/ls-workspace":
            await self.ls_workspace()
        elif cmd == "/cancel-all-messages":
            self.cancel_pending_messages()
        elif cmd == "/cancel-message":
            self.cancel_last_pending_message()
        elif cmd == "/help":
            await self.show_help()
        elif cmd in ("/config", "/settings"):
            self.open_config_panel()
        elif cmd == "/models":
            self.open_config_panel(["models"])
        elif cmd == "/vars":
            await self._ui.add_message(
                "agent",
                "`/vars` has been removed. Use `/help` to see available commands.",
            ).finish()
        else:
            await self._ui.add_message(
                "agent",
                f"Unknown command: `{cmd}`\n\nType `/help` to see all available commands.",
            ).finish()
        return SubmitAction.NONE, ""

    # ── Actions ───────────────────────────────────────────────────────────────

    async def clear_conv(self) -> None:
        """Clear all conversation context, leaving an empty chat."""
        if self._agent_running:
            # A still-running turn would write the cleared conversation back
            # into state (and schedule its summarization) when it finishes.
            await self._cancel_turn()
        self._awaiting_approval = False  # the prompt widget is removed with the messages
        self._clear_pending_queue()
        if self._service is not None:
            try:
                await self._service.clear_context()
            except Exception:
                logger.exception("Failed to clear service context")
        self._clear_chat()

    def _clear_chat(self) -> None:
        self._ui.clear_messages()
        self._ui.clear_turn_status()
        self._active_turn_status = None

    async def compact(self, instructions: str = "") -> None:
        """Summarize the conversation, following the user's *instructions* if
        any, then clear the UI down to just the "/compact" command.

        It counts as the agent running: messages sent meanwhile are queued, and
        it can be stopped, which leaves the conversation as it was.
        """
        assert self._service is not None
        self._agent_running = True
        self._turn_task = asyncio.current_task()
        compacting = self._ui.add_activity("Compacting")
        try:
            await self._service.compact_chat_history(instructions=instructions or None)
        except Exception as exc:
            logger.exception("Failed to compact chat history")
            await self._ui.add_message("agent", f"✗ Couldn't compact: {exc}").finish()
        else:
            self._clear_chat()
            command = f"/compact {instructions}".strip()
            await self._ui.add_message("user", escape_markup(command)).finish()
        finally:
            compacting.dismiss()
            self._agent_running = False
            self._turn_task = None
        await self._drain_loop()

    async def resume(self, choice: str = "") -> None:
        """List the workspace's earlier conversations, or carry on the one
        numbered *choice* in that list, showing it as the agent remembers it."""
        if self._agent_running:
            await self._ui.add_message("agent", _AGENT_RUNNING).finish()
            return
        if self._service is None or self._workspace_root is None:
            return
        conversations = await list_desktop_conversations(
            self._workspace_root, current_session_id=self._session_id
        )
        if not choice:
            await self._ui.add_message("agent", _format_conversations(conversations)).finish()
            return
        index = int(choice) - 1 if choice.isdigit() else -1
        if not 0 <= index < len(conversations):
            await self._ui.add_message(
                "agent", "Type `/resume` to see the conversations you can carry on."
            ).finish()
            return
        conversation = conversations[index]
        error = await self._rebuild_agent(self._base_config, session_id=conversation.session_id)
        if error is not None:
            await self._ui.add_message(
                "agent", f"Could not resume the conversation: {escape_markup(error)}"
            ).finish()
            return
        await self._show_resumed_conversation()

    async def _show_resumed_conversation(self) -> None:
        """Replace the chat with the conversation the agent now carries on."""
        assert self._service is not None
        self._clear_pending_queue()
        self._clear_chat()
        transcript = await self._service.get_transcript()
        if transcript.compacted:
            await self._ui.add_message(
                "agent", "_Earlier turns of this conversation were compacted._"
            ).finish()
        for turn in transcript.turns:
            await self._ui.add_message("user", escape_markup(turn.user_message)).finish()
            if turn.agent_response:
                await self._ui.add_message("agent", turn.agent_response).finish()
        if transcript.pending is not None:
            self._active_turn_status = self._ui.add_turn_status_bar()
            self._active_turn_status.wait_for_user()
        if isinstance(transcript.pending, ApprovalRequiredEvent):
            self._show_approval_prompt(transcript.pending)
        elif transcript.pending is not None:
            await self._show_choice_prompt(
                transcript.pending.content, list(transcript.pending.choices)
            )

    async def show_help(self) -> None:
        """Display all available slash commands with descriptions."""
        await self._ui.add_message("agent", format_help_message()).finish()

    # ── Config panel (/config, /settings, /models) ────────────────────────────

    def open_config_panel(self, start_path: list[str] | None = None) -> None:
        """Open the selection-driven config panel, optionally jumping to a sub-node."""
        cfg = self._cfg or self._base_config
        tools = self._service.builtin_tools if self._service is not None else {}
        root = build_config_tree(tools)
        values = build_initial_values(cfg, _theme.active_name)
        values["show_tool_calls"] = "on" if self._show_tool_calls else "off"
        for name in tools:
            values[TOOL_FIELD_PREFIX + name] = (
                "off"
                if name in cfg.disabled_tools
                else "on"
                if name in cfg.enabled_tools
                else "default"
            )
        initial_mcp_servers = load_global_mcp_servers()
        self._ui.open_config_panel(
            root, values, start_path or [], self._apply_config_changes, initial_mcp_servers
        )

    async def _apply_config_changes(
        self, changes: dict[str, str], mcp_servers: list[MCPServerSpec] | None = None
    ) -> str | None:
        """Apply staged changes from the config panel: all of them, or none when one
        fails. Returns an error string, or None."""
        error = await self._apply_agent_changes(changes, mcp_servers)
        if error is None:
            self._apply_display_changes(changes)
        return error

    def _apply_display_changes(self, changes: dict[str, str]) -> None:
        if "theme" in changes:
            _theme.set_active(changes["theme"])
            self._ui.refresh_theme()
            save_settings_values({"theme": changes["theme"]})

        if "tips" in changes:
            _tips.set_enabled(changes["tips"] == "on")
            self._ui.refresh_tips()
            save_settings_values({"tips": changes["tips"]})

        if "show_tool_calls" in changes:
            self._show_tool_calls = changes["show_tool_calls"] == "on"
            save_settings_values({"show_tool_calls": self._show_tool_calls})

    async def _apply_agent_changes(
        self, changes: dict[str, str], mcp_servers: list[MCPServerSpec] | None
    ) -> str | None:
        """Rebuild the agent with those of *changes* it depends on, and save them."""
        tool_changes = {
            k.removeprefix(TOOL_FIELD_PREFIX): v
            for k, v in changes.items()
            if k.startswith(TOOL_FIELD_PREFIX)
        }
        raw_changes = {
            k: v
            for k, v in changes.items()
            if k not in ("theme", "tips", "show_tool_calls") and not k.startswith(TOOL_FIELD_PREFIX)
        }
        new_cfg, error = updated_config(self._base_config, raw_changes)
        if error is not None:
            return error
        if tool_changes:
            tool_lists: dict[str, list[str]] = {}
            for field, state in (("disabled_tools", "off"), ("enabled_tools", "on")):
                kept = set(getattr(self._base_config, field)) - tool_changes.keys()
                chosen = {name for name, value in tool_changes.items() if value == state}
                tool_lists[field] = sorted(kept | chosen)
            new_cfg = new_cfg.updated(tool_lists)

        if not raw_changes and not tool_changes and mcp_servers is None:
            return None

        if self._agent_running:
            return "Agent is running — stop it first."

        # Check API keys against the new config, so a key staged in the same
        # apply as the provider switch counts.
        for field in ("provider", "secondary_provider"):
            if field not in raw_changes:
                continue
            provider = getattr(new_cfg, field)
            for key in PROVIDER_SPECS[provider].required_fields:
                if (
                    key.secret
                    and not key.optional
                    and not getattr(new_cfg, key.field)
                    and not has_other_auth(key)
                ):
                    return format_missing_api_key_message(provider, key.field)

        error = await self._rebuild_agent(new_cfg, mcp_servers)
        if error is None:
            if mcp_servers is not None:
                save_global_mcp_servers(mcp_servers)
            persistable = {
                k: v
                for k, v in raw_changes.items()
                if k not in _SESSION_ONLY_FIELDS and k not in CREDENTIAL_FIELDS
            }
            if persistable:
                save_settings_values(persistable)
            if tool_changes:
                save_settings_values(
                    {
                        "disabled_tools": new_cfg.disabled_tools,
                        "enabled_tools": new_cfg.enabled_tools,
                    }
                )
            credentials = {k: v for k, v in raw_changes.items() if k in CREDENTIAL_FIELDS}
            if credentials:
                save_secret_values(credentials)
        return error

    async def _rebuild_agent(
        self,
        new_base_config: OpenDataSciConfig,
        mcp_servers: list[MCPServerSpec] | None = None,
        *,
        session_id: str | None = None,
    ) -> str | None:
        """Boot a fresh agent from *new_base_config*, swapping it in only on success.

        A bad model/provider switch never leaves the user without a working
        session: the current one is untouched until the new agent has booted.
        Returns an error string on failure, or ``None`` on success.

        *mcp_servers*, when given, overrides the global file's MCP
        servers for this rebuild (used by the /config panel to apply staged
        additions/removals before they're persisted to disk).

        The new agent carries on the conversation of *session_id*, by default
        the current one.
        """
        if mcp_servers is None:
            mcp_servers = load_global_mcp_servers()
        try:
            await self._open_session(new_base_config, mcp_servers, session_id or self._session_id)
        except Exception as exc:
            return str(exc)
        return None

    async def _open_session(
        self, base_config: OpenDataSciConfig, mcp_servers: list[MCPServerSpec], session_id: str
    ) -> None:
        """Boot an agent from *base_config* for the conversation *session_id*,
        then close the current one, if any, and watch the new one in its place.

        Raises what booting raised, leaving the current agent as it was.
        """
        cfg = base_config.updated(
            {"desktop": {"mcp_servers": self._agent_mcp_servers(mcp_servers)}}
        )
        exit_stack = AsyncExitStack()
        try:
            agent = await exit_stack.enter_async_context(
                create_desktop_agent(
                    self._workspace_path,
                    session_id=session_id,
                    config=cfg,
                    pull_user_messages=self._pull_queued_messages,
                )
            )
        except BaseException:
            await exit_stack.aclose()
            raise
        workspace_path = Path(agent.workspace.get_reference())

        self._stop_watchers()
        await self._exit_stack.aclose()
        self._exit_stack = exit_stack
        self._service = OpenDataSciTuiService(agent=agent, workspace_path=workspace_path)
        self._session_id = session_id
        self._workspace_root = workspace_path
        self._base_config = base_config
        self._cfg = cfg
        self._start_watchers()

        self._ui.set_workspace_root(workspace_path)
        self._notify_mcp_changes()

    def _notify_mcp_changes(self) -> None:
        """Tell the user which MCP servers went down, or came back, since last told."""
        assert self._service is not None
        down = self._service.unreachable_mcp_servers
        for name in down.keys() - self._down_mcp_servers:
            self._ui.show_notice(f"MCP server {name} isn't available: {down[name]}", warning=True)
        cfg = self._cfg or self._base_config
        configured = {server.name for server in cfg.desktop.mcp_servers}
        for name in (self._down_mcp_servers - down.keys()) & configured:
            self._ui.show_notice(f"MCP server {name} is now available")
        self._down_mcp_servers = set(down)

    async def _cancel_turn(self) -> None:
        """Cancel the running turn and wait for it to end, so it writes nothing
        to the conversation afterwards."""
        turn = self._turn_task
        self._ui.stop_agent()
        if turn is None:
            return
        turn.cancel()  # the UI only cancels the turns it started
        _, pending = await asyncio.wait({turn}, timeout=_STOP_TIMEOUT_SECONDS)
        if pending:
            logger.warning("The agent's turn is still running after being stopped")

    async def stop_agent(self) -> None:
        """Stop the currently running agent turn, which the agent still remembers."""
        if not self._agent_running:
            await self._ui.add_message("agent", "No agent is currently running.").finish()
            return
        await self._cancel_turn()
        await self._ui.add_message("agent", "Agent stopped. You can continue from here.").finish()

    def cancel_pending_messages(self) -> None:
        """Discard every message currently queued behind a running agent turn.

        No output: the queued pills disappearing from the UI is the feedback.
        """
        for message in self._pending_queue.cancel_all():
            self._discard_pending_handle(message.id)

    def cancel_last_pending_message(self) -> None:
        """Discard only the most recently queued message. No output — see above."""
        message = self._pending_queue.cancel_last()
        if message is not None:
            self._discard_pending_handle(message.id)

    def _discard_pending_handle(self, message_id: int) -> None:
        handle = self._pending_handles.pop(message_id, None)
        if handle is not None:
            handle.remove()

    def _clear_pending_queue(self) -> None:
        """Silently drop all queued messages (used by /clear)."""
        for message in self._pending_queue.cancel_all():
            self._discard_pending_handle(message.id)

    async def ls_workspace(self) -> None:
        if self._service is None:
            await self._ui.add_message("agent", "_Not loaded yet._").finish()
            return
        try:
            files = self._service.get_workspace_files()
        except Exception as exc:
            await self._ui.add_message("agent", f"✗ {exc}").finish()
            return
        self._ui.show_workspace_panel(files)
