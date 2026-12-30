"""Textual widgets for OpenDataSci TUI v2."""

import asyncio
import bisect
import logging
import re
import time
from pathlib import Path

from rich.highlighter import Highlighter
from rich.markup import escape
from rich.rule import Rule
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.css.query import NoMatches
from textual.message import Message
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import Markdown as TUIMarkdown
from textual.widgets import Static, TextArea
from textual.widgets.markdown import MarkdownStream

try:
    from textual.widgets import Image as _TUIImage  # type: ignore[attr-defined]
except ImportError:
    _TUIImage = None

from opendatasci._tui import tips
from opendatasci._tui.adapter import INPUT_PLACEHOLDER
from opendatasci._tui.chat.commands import SLASH_COMMAND_ARGUMENT_HINTS, SLASH_COMMANDS
from opendatasci._tui.chat.models import SPINNER, SPINNER_INTERVAL
from opendatasci._tui.chat.path_links import path_link_parser
from opendatasci._tui.style.theme import active as theme

logger = logging.getLogger(__name__)


# A Markdown link, whose URL has nothing that could end the action it is put in.
_LINK = re.compile(r"\[([^\[\]]+)\]\((https://[\w./%+~:-]+)\)")


def _with_links(text: str) -> str:
    """*text* as Rich markup, its Markdown links made clickable in a :class:`_LinkedText`."""
    parts = _LINK.split(text)  # text, label, URL, text, ...
    markup = escape(parts[0])
    for label, url, rest in zip(parts[1::3], parts[2::3], parts[3::3], strict=True):
        markup += f"[@click=open_link('{url}')][underline]{escape(label)}[/][/]{escape(rest)}"
    return markup


class _LinkedText(Static):
    """Text whose links (see :func:`_with_links`) open when clicked."""

    def action_open_link(self, url: str) -> None:
        self.app.open_url(url)


def _scroll_is_at_bottom(container: ScrollableContainer) -> bool:
    """True when *container* is scrolled to (within one row of) the bottom."""
    return container.scroll_offset.y >= container.max_scroll_y - 1


class CommandHighlighter(Highlighter):
    """Highlight a valid (or partial) slash command at the start of input."""

    _sorted_commands: list[str] = sorted(SLASH_COMMANDS)

    def highlight(self, text: Text) -> None:
        plain = text.plain
        if not plain.startswith("/"):
            return
        token = plain.split()[0] if plain.split() else plain
        is_valid = token in SLASH_COMMANDS
        if not is_valid:
            idx = bisect.bisect_left(self._sorted_commands, token)
            is_prefix = idx < len(self._sorted_commands) and self._sorted_commands[idx].startswith(
                token
            )
        else:
            is_prefix = False
        if is_valid or is_prefix:
            text.stylize(f"bold {theme['accent']}", 0, len(token))


class AppHeader(Widget):
    """Docked top bar: logo left, version/workspace info right."""

    DEFAULT_CSS = """
    #header-layout { layout: horizontal; height: 6; }
    """

    def __init__(
        self,
        version: str,
        workspace: str,
        workspace_name: str | None = None,
    ) -> None:
        super().__init__()
        self._version = version
        self._workspace = workspace
        self._workspace_name = workspace_name
        self._background_tasks: str = ""
        _logo_path = Path(__file__).parents[5] / "docs" / "logo.png"
        self._use_image = _TUIImage is not None and _logo_path.exists()
        self._logo_path = _logo_path

    def compose(self) -> ComposeResult:
        with Horizontal(id="header-layout"):
            if self._use_image:
                yield _TUIImage(self._logo_path, id="header-logo")
            else:
                yield Static(id="header-logo")
            yield Static(id="header-info")

    def on_mount(self) -> None:
        if not self._use_image:
            self._render_logo()
        self._render_info()

    def _render_logo(self) -> None:
        bold = f"bold {theme['logo']}"
        t = Text()
        t.append("OpenDataSci", style=bold)
        self.query_one("#header-logo", Static).update(t)

    def _render_info(self) -> None:
        lbl = theme["text_secondary"]
        t = Text()
        t.append("Version    ", style=lbl)
        version_str = f"v{self._version}"
        t.append(version_str, style=f"bold {theme['logo']}")
        t.append("\n")
        t.append("Workspace  ", style=lbl)
        t.append(self._workspace, style=theme["text_primary"])
        if self._workspace_name:
            t.append("   Workspace  ", style=lbl)
            t.append(self._workspace_name, style=theme["accent"])
        if self._background_tasks:
            t.append("\n")
            t.append("Background ", style=lbl)
            t.append(self._background_tasks, style=theme["accent"])
        self.query_one("#header-info", Static).update(t)

    def set_workspace(self, name: str | None) -> None:
        self._workspace_name = name
        self._render_info()

    def set_background_tasks(self, description: str) -> None:
        """Update the "running background tasks" line, or clear it if *description* is empty."""
        self._background_tasks = description
        self._render_info()


def format_duration(seconds: int) -> str:
    """*seconds* as e.g. "45s", "2min" or "2min 05s"."""
    if seconds < 60:
        return f"{seconds}s"
    mins, secs = divmod(seconds, 60)
    return f"{mins}min {secs:02d}s" if secs else f"{mins}min"


def _live(text: str, spin_idx: int, start: float) -> str:
    """*text* as something still going on: a spinner before it, the time since *start* after."""
    elapsed = int(time.monotonic() - start)
    suffix = f" · {format_duration(elapsed)}" if elapsed else ""
    return f"{SPINNER[spin_idx]} {text}{suffix}"


# Above this size, the footer warns that the context is long.
LONG_CONTEXT_TOKENS = 150_000


class TurnStatusBar(Static):
    """What the user can do about the turn (stop it, or answer), and the size of
    the agent's context."""

    DEFAULT_CSS = """
    TurnStatusBar {
        width: auto;
        height: auto;
        padding: 0 2;
        margin-bottom: 0;
        text-align: right;
    }
    """

    _WORKING = "Esc to stop"
    _WAITING = "Waiting for you"

    class ContextChanged(Message):
        """Posted with the new size of the context, in tokens."""

        def __init__(self, tokens: int) -> None:
            self.tokens = tokens
            super().__init__()

    def __init__(self) -> None:
        super().__init__()
        self._status = self._WORKING
        self._context_tokens: int | None = None

    def on_mount(self) -> None:
        self._refresh_label()

    @staticmethod
    def _fmt_tokens(n: int) -> str:
        """Format token count as truncated-to-one-decimal thousands, e.g. 3250 → '3.2k'."""
        k = (n // 100) / 10
        return f"{k:.1f}k"

    def _context_size(self) -> str:
        if self._context_tokens is None or self._context_tokens > LONG_CONTEXT_TOKENS:
            return ""  # unknown, or said by the TipsBar's warning
        return f"Context: {self._fmt_tokens(self._context_tokens)} tokens"

    def _refresh_label(self) -> None:
        label = " | ".join(filter(None, [self._status, self._context_size()]))
        self.update(f"[{theme['text_muted']}]{label}[/{theme['text_muted']}]")

    def update_context(self, context_tokens: int | None) -> None:
        """Update the context size and re-render the label."""
        self._context_tokens = context_tokens
        self._refresh_label()
        self.post_message(self.ContextChanged(context_tokens or 0))

    def wait_for_user(self) -> None:
        self._set_status(self._WAITING)

    def resume(self) -> None:
        """The agent works again after :meth:`wait_for_user`."""
        self._set_status(self._WORKING)

    def stop(self) -> None:
        self._set_status("")

    def _set_status(self, status: str) -> None:
        self._status = status
        self._refresh_label()


# Short, discoverable tips — cycled round-robin by TipsBar regardless of
# what the user is doing, so people find features they'd otherwise only see
# by reading /help.
_TIPS: tuple[str, ...] = (
    # Ordered most-to-least useful: gateways and everyday-workflow speedups
    # first, one-off/niche/rarely-touched actions last.
    "Tip: type /help to see all commands",
    "Tip: type @path/to/file to attach a file",
    "Tip: press Tab to autocomplete a command or file path",
    "Tip: press ↑ / ↓ to browse your input history",
    "Tip: type /config (or /settings) to configure the app",
    "Tip: press Esc to stop the agent mid-turn",
    "Tip: type /models to switch the active provider or model",
    "Tip: type /compact to summarise a long conversation",
    "Tip: type /clear to wipe the conversation and start fresh",
    "Tip: type /ls-workspace to list your workspace files",
    "Tip: type /cancel-message to drop the last queued message",
    "Tip: press Ctrl+L to clear the conversation",
    "Tip: disable tips in /config (or /settings) menu",
)

_TIP_INTERVAL_SECONDS = 7


class TipsBar(Static):
    """Rotating one-line tip docked at the footer's left — always cycling,
    independent of agent/turn state. While the context is long, a warning
    takes its place, even with the tips turned off."""

    DEFAULT_CSS = """
    TipsBar {
        width: 1fr;
        height: 1;
        text-wrap: nowrap;
        text-overflow: ellipsis;
        padding: 0 2;
        color: $ods-text-muted;
    }
    TipsBar.-warning {
        height: auto;
        max-height: 2;
        text-wrap: wrap;
        color: $ods-warning;
    }
    """

    def __init__(self) -> None:
        super().__init__("")
        self._index = 0
        self._context_tokens = 0

    def on_mount(self) -> None:
        self._render_tip()
        self.set_interval(_TIP_INTERVAL_SECONDS, self._tick)

    def _tick(self) -> None:
        self._index = (self._index + 1) % len(_TIPS)
        self._render_tip()

    def _render_tip(self) -> None:
        is_long = self._context_tokens > LONG_CONTEXT_TOKENS
        self.set_class(is_long, "-warning")
        if is_long:
            size = self._context_tokens // 1000
            self.update(f"Context is {size}k tokens: /compact it or /clear to start a new chat")
        else:
            self.update(_TIPS[self._index] if tips.enabled else "")

    def update_context(self, tokens: int) -> None:
        self._context_tokens = tokens
        self._render_tip()

    def apply_settings(self) -> None:
        """Re-render immediately after /config (or /settings) ▸ Display ▸ Tips is toggled."""
        self._render_tip()


class MessageBubble(Widget):
    """A single chat message — user, agent (streaming), or question.

    Agent-role bubbles stream their Markdown through Textual's own
    ``Markdown.get_stream()`` (``MarkdownStream``), which owns the
    coalescing/backpressure that used to be hand-rolled here with a flush
    timer and a dirty flag.

    Two invariants keep this race-free:

    - ``_ready`` (set once ``on_mount`` has created the stream) makes
      ``append``/``set_content``/``finish`` safe to call at any point,
      including synchronously right after construction, before Textual has
      even mounted the widget — the original source of the "empty agent
      bubble" bug this class used to work around with ``_dirty``.
    - ``_written_len`` is a cursor into ``_content``: only the *unwritten*
      tail is ever sent to the stream, and ``_write_lock`` serialises all
      writers (the mount-time bootstrap and any concurrent
      append/set_content/finish call) so content set at construction and a
      call arriving immediately after can never be double-written.
    """

    def __init__(self, role: str, content: str = "", *, workspace_root: Path | None = None) -> None:
        super().__init__()
        self._role = role
        self._workspace_root = workspace_root  # agent messages link the paths under it
        self._content = content
        self._inner: Static | TUIMarkdown | None = None
        self._stream: MarkdownStream | None = None
        self._written_len = 0  # how much of self._content has reached the stream
        self._write_lock = asyncio.Lock()
        self._ready = asyncio.Event()  # set once the stream exists (post on_mount)
        self.add_class(role)

    def compose(self) -> ComposeResult:
        inner: Static | TUIMarkdown
        if self._role == "agent":
            root = self._workspace_root
            md = TUIMarkdown("", parser_factory=path_link_parser(root) if root else None)
            md.code_dark_theme = "github-dark"  # type: ignore[attr-defined]
            inner = md
        else:
            inner = Static("")
        self._inner = inner
        yield inner

    def on_mount(self) -> None:
        self._refresh_content()
        if self._role == "agent":
            self.run_worker(self._bootstrap_stream(), exit_on_error=False)
        else:
            self._ready.set()

    async def _bootstrap_stream(self) -> None:
        """Create the stream and flush any content set before mount, then open the gate."""
        try:
            async with self._write_lock:
                await self._open_stream_locked()
                await self._write_pending_locked()
        except Exception:
            logger.exception("MessageBubble stream bootstrap failed — agent content may be stale")
        finally:
            self._ready.set()

    async def _open_stream_locked(self) -> None:
        """Create a fresh MarkdownStream and let its background task take its first step.

        A task cancelled before it has ever run doesn't reach the
        try/except around ``MarkdownStream._run``'s loop, so
        ``MarkdownStream.stop()`` re-raises ``CancelledError`` instead of
        absorbing it. The ``sleep(0)`` yield lets the task start so a later
        stop() (e.g. from ``finish()`` right after ``_bootstrap_stream``, with
        nothing ever written) is clean. Caller holds ``_write_lock``.
        """
        assert isinstance(self._inner, TUIMarkdown)
        self._stream = TUIMarkdown.get_stream(self._inner)
        await asyncio.sleep(0)

    async def _ensure_stream_locked(self) -> None:
        """Open a stream if one isn't already open. Caller holds ``_write_lock``."""
        if self._stream is None:
            await self._open_stream_locked()

    async def _write_pending_locked(self) -> None:
        """Send whatever of self._content hasn't reached the stream yet. Caller holds the lock."""
        if self._stream is None:
            return
        pending = self._content[self._written_len :]
        if pending:
            self._written_len = len(self._content)
            await self._stream.write(pending)

    def _refresh_content(self) -> None:
        inner = self._inner
        if inner is None:
            return
        role = self._role
        content = self._content
        if role == "user":
            assert isinstance(inner, Static)
            try:
                inner.update(Text.from_markup(content))
            except Exception:
                inner.update(Text(content))
        elif role == "question":
            assert isinstance(inner, Static)
            try:
                inner.update(Text.from_markup(content))
            except Exception:
                inner.update(Text(content))
        elif role == "error":
            assert isinstance(inner, Static)
            try:
                markup = f"[bold {theme['error']}]{escape(content)}[/bold {theme['error']}]"
                inner.update(Text.from_markup(markup))
            except Exception:
                inner.update(Text(content))
        # "agent" rendering is handled entirely by the MarkdownStream.

    async def append(self, chunk: str) -> None:
        if self._role != "agent":
            self._content += chunk
            self._refresh_content()
            return
        await self._ready.wait()
        async with self._write_lock:
            await self._ensure_stream_locked()
            self._content += chunk
            await self._write_pending_locked()

    async def set_content(self, text: str) -> None:
        if self._role != "agent":
            self._content = text
            self._refresh_content()
            return
        await self._ready.wait()
        async with self._write_lock:
            assert isinstance(self._inner, TUIMarkdown)
            # MarkdownStream only appends; a wholesale replace stops the
            # current stream and rewrites the widget directly. No fresh
            # stream is opened here — every current caller follows
            # set_content() with finish() and nothing else, so eagerly
            # reopening one would just be cancelled unused. append()
            # reopens lazily via _ensure_stream_locked() if it's ever
            # called after a set_content().
            if self._stream is not None:
                await self._stream.stop()
                self._stream = None
            self._content = text
            await self._inner.update(text)
            self._written_len = len(text)

    async def finish(self) -> None:
        if self._role != "agent":
            self._refresh_content()
            return
        await self._ready.wait()
        async with self._write_lock:
            await self._write_pending_locked()
            if self._stream is not None:
                await self._stream.stop()


class CompletionPopup(Static):
    """File-path completion list shown above the input bar when typing @references."""

    def show_matches(self, matches: list[str], selected: int) -> None:
        lines = []
        for i, m in enumerate(matches):
            safe_match = escape(m)
            if i == selected:
                lines.append(f"[bold {theme['accent']}]▸ {safe_match}[/bold {theme['accent']}]")
            else:
                lines.append(f"  [{theme['text_muted']}]{safe_match}[/{theme['text_muted']}]")
        self.update(Text.from_markup("\n".join(lines)))
        self.add_class("active")

    def hide(self) -> None:
        self.remove_class("active")
        self.update("")


class _InputHistory:
    """Keyboard-navigable history of submitted inputs.

    Index convention: -1 = not navigating (showing live input or draft).
    0 = most-recent entry, 1 = second-most-recent, etc.
    """

    def __init__(self) -> None:
        self._history: list[str] = []
        self._index: int = -1
        self._draft: str = ""

    def push(self, text: str) -> None:
        """Append *text* to history, ignoring consecutive duplicates."""
        if text and (not self._history or self._history[-1] != text):
            self._history.append(text)
        self._index = -1
        self._draft = ""

    def navigate(self, direction: int, current_value: str) -> str | None:
        """Return the entry to display after a navigation key press.

        *direction* is -1 for UP (older) and +1 for DOWN (newer).
        Returns the text to show, or None when the key has no effect.
        """
        if not self._history:
            return None
        if self._index == -1:
            if direction == 1:
                return None  # DOWN with no active navigation — nothing to do
            self._draft = current_value
            self._index = 0
        elif direction == -1:
            if self._index >= len(self._history) - 1:
                return None  # Already at the oldest entry
            self._index += 1
        else:
            self._index -= 1
            if self._index < 0:
                self._index = -1
                return self._draft
        return self._history[-(self._index + 1)]


def _command_argument_hint(value: str) -> str:
    """What to show after *value* when it is a command that takes text (e.g.
    "/compact"), until the user starts typing that text; empty otherwise."""
    command = value.rstrip(" ")
    hint = SLASH_COMMAND_ARGUMENT_HINTS.get(command)
    if hint is None or value.count(" ") > 1:
        return ""
    return hint if value != command else f" {hint}"


class SmartInput(TextArea):
    """The message box: text wraps, and the box grows to show all of it.

    Enter posts :class:`Submitted`. Pastes of several lines are posted as
    :class:`Pasted`, so the controller can store them as a ``PasteAttachment``
    and display a compact pill in the UI; others are inserted.

    Tab is intercepted here (at the focused-widget level) so it fires before
    the Screen's default ``focus_next`` binding, enabling completion cycling.
    Up/Down are posted as :class:`VerticalMove`: they cycle the completion popup,
    move through the wrapped text or navigate the submission history.
    After a command that takes text (``/compact``, ``/when-done``), a dimmed hint
    says what to type.
    """

    BINDINGS = [
        Binding("tab", "tab_complete_forward", show=False),
    ]

    class Submitted(Message):
        """Posted when Enter is pressed."""

        def __init__(self, value: str) -> None:
            self.value = value
            super().__init__()

    class Pasted(Message):
        """Posted when the user pastes multi-line text into the input."""

        def __init__(self, text: str) -> None:
            self._text = text
            super().__init__()

    class TabComplete(Message):
        """Posted when Tab is pressed to trigger slash-command or @file completion."""

        def __init__(self, direction: int = 1) -> None:
            self._direction = direction
            super().__init__()

    class VerticalMove(Message):
        """Posted when Up (*direction* -1) or Down (+1) is pressed."""

        def __init__(self, direction: int) -> None:
            self.direction = direction
            super().__init__()

    def __init__(self, *, placeholder: str = "", id: str | None = None) -> None:
        super().__init__(placeholder=placeholder, id=id, highlight_cursor_line=False)
        self._input_history = _InputHistory()
        self._highlighter = CommandHighlighter()

    @property
    def value(self) -> str:
        """The text typed. Setting it moves the cursor to the end."""
        return self.text

    @value.setter
    def value(self, value: str) -> None:
        self.text = value
        self.cursor_position = len(value)

    @property
    def cursor_position(self) -> int:
        """The cursor's index in :attr:`value`."""
        return len(self.get_text_range((0, 0), self.cursor_location))

    @cursor_position.setter
    def cursor_position(self, index: int) -> None:
        before = self.value[:index]
        self.cursor_location = (before.count("\n"), len(before) - before.rfind("\n") - 1)

    def get_line(self, line_index: int) -> Text:
        line = super().get_line(line_index)
        if line_index == 0:
            self._highlighter.highlight(line)
        return line

    def update_suggestion(self) -> None:
        # Shown at the cursor, so only when that is where the text ends.
        self.suggestion = _command_argument_hint(self.value) if self.cursor_at_end_of_text else ""

    def on_text_area_selection_changed(self) -> None:
        self.update_suggestion()

    def action_cursor_right(self, select: bool = False) -> None:
        # The only suggestions are hints of what to type, not text to accept.
        if select or not self.cursor_at_end_of_text:
            super().action_cursor_right(select)

    def action_cursor_up(self, select: bool = False) -> None:
        if select:
            super().action_cursor_up(select)
        else:
            self.post_message(self.VerticalMove(-1))

    def action_cursor_down(self, select: bool = False) -> None:
        if select:
            super().action_cursor_down(select)
        else:
            self.post_message(self.VerticalMove(1))

    def move_cursor_row(self, direction: int) -> bool:
        """Move the cursor a row up (*direction* -1) or down (+1) in the wrapped text.

        Returns False, without moving it, when there is no such row.
        """
        row = self.wrapped_document.location_to_offset(self.cursor_location).y + direction
        if not 0 <= row < self.wrapped_document.height:
            return False
        if direction < 0:
            super().action_cursor_up()
        else:
            super().action_cursor_down()
        return True

    def push_history(self, text: str) -> None:
        """Store a submitted text in history."""
        self._input_history.push(text)

    def navigate_history(self, direction: int) -> bool:
        """Navigate history (direction=-1=UP older, +1=DOWN newer).

        Returns True when navigation occurred and the input value was updated.
        """
        result = self._input_history.navigate(direction, self.value)
        if result is None:
            return False
        self.value = result
        return True

    async def _on_key(self, event: events.Key) -> None:
        # Not a binding: TextArea's own handler, called next unless the default
        # is prevented, inserts a new line before bindings are looked up.
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self.value))

    def action_tab_complete_forward(self) -> None:
        self.post_message(self.TabComplete(direction=1))

    def action_paste(self) -> None:
        # Ctrl+V pastes like the terminal's own paste: several lines become an attachment.
        text = self.app.clipboard
        if "\n" in text:
            self.post_message(self.Pasted(text))
        else:
            super().action_paste()

    async def _on_paste(self, event: events.Paste) -> None:
        # Textual calls TextArea's own handler next, which inserts the text,
        # unless the default is prevented. Stopped, or the app pastes it again.
        event.stop()
        if "\n" in event.text:
            event.prevent_default()
            self.post_message(self.Pasted(event.text))


class AttachmentBar(Static):
    """Shows a paste-attachment pill above the input bar.

    Becomes visible (via the ``active`` CSS class) when a paste attachment is
    pending; hidden again on submission or Esc.
    """

    def show_pill(self, label: str) -> None:
        safe = escape(label)
        markup = (
            f"[bold {theme['accent']}]{safe}[/bold {theme['accent']}]"
            f"  [dim {theme['text_muted']}](Esc to discard)[/dim {theme['text_muted']}]"
        )
        self.update(Text.from_markup(markup))
        self.add_class("active")

    def hide(self) -> None:
        self.remove_class("active")
        self.update("")


class WorkspacePanel(Widget):
    """Scrollable file listing panel shown below the input bar for /ls-workspace.

    Up/Down to navigate, Escape or Ctrl+C to close.
    """

    BINDINGS = [
        Binding("ctrl+c", "close_panel", show=False),
        Binding("escape", "close_panel", show=False),
        Binding("up", "move_up", show=False),
        Binding("down", "move_down", show=False),
        Binding("home", "move_home", show=False),
        Binding("end", "move_end", show=False),
        Binding("pageup", "move_page_up", show=False),
        Binding("pagedown", "move_page_down", show=False),
    ]

    can_focus = True
    PAGE_SIZE = 12

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._files: list[str] = []
        self._selected: int = 0
        self._offset: int = 0

    def compose(self) -> ComposeResult:
        yield Static(id="workspace-panel-content")

    def show_files(self, files: list[str]) -> None:
        self._files = files
        self._selected = 0
        self._offset = 0
        self.add_class("active")
        self.focus()
        self._update_content()

    def _update_content(self) -> None:
        files = self._files
        content_widget = self.query_one("#workspace-panel-content", Static)
        if not files:
            content_widget.update(
                Text.from_markup(
                    f"[dim {theme['text_secondary']}]No files in active workspace.[/dim {theme['text_secondary']}]"
                )
            )
            return

        count = len(files)
        hint = (
            f"[dim {theme['text_secondary']}]"
            f"↑↓ navigate  PgUp/PgDn page  Home/End jump  Esc close  "
            f"{count} file{'s' if count != 1 else ''}"
            f"[/dim {theme['text_secondary']}]"
        )
        lines = [hint]
        visible = files[self._offset : self._offset + self.PAGE_SIZE]
        for i, name in enumerate(visible):
            abs_idx = self._offset + i
            if abs_idx == self._selected:
                lines.append(f"[bold {theme['accent']}]▸ {name}[/bold {theme['accent']}]")
            else:
                lines.append(f"  [{theme['text_secondary']}]{name}[/{theme['text_secondary']}]")
        if count > self.PAGE_SIZE:
            lo = self._offset + 1
            hi = min(self._offset + self.PAGE_SIZE, count)
            lines.append(
                f"[dim {theme['text_secondary']}]  {lo}–{hi} of {count}[/dim {theme['text_secondary']}]"
            )
        content_widget.update(Text.from_markup("\n".join(lines)))

    def action_move_up(self) -> None:
        if self._selected > 0:
            self._selected -= 1
            if self._selected < self._offset:
                self._offset = self._selected
            self._update_content()

    def action_move_down(self) -> None:
        if self._selected < len(self._files) - 1:
            self._selected += 1
            if self._selected >= self._offset + self.PAGE_SIZE:
                self._offset = self._selected - self.PAGE_SIZE + 1
            self._update_content()

    def action_move_home(self) -> None:
        if not self._files:
            return
        self._selected = 0
        self._offset = 0
        self._update_content()

    def action_move_end(self) -> None:
        if not self._files:
            return
        self._selected = len(self._files) - 1
        self._offset = max(0, len(self._files) - self.PAGE_SIZE)
        self._update_content()

    def action_move_page_up(self) -> None:
        if not self._files or self._selected == 0:
            return
        self._selected = max(0, self._selected - self.PAGE_SIZE)
        if self._selected < self._offset:
            self._offset = self._selected
        self._update_content()

    def action_move_page_down(self) -> None:
        if not self._files or self._selected >= len(self._files) - 1:
            return
        self._selected = min(len(self._files) - 1, self._selected + self.PAGE_SIZE)
        if self._selected >= self._offset + self.PAGE_SIZE:
            self._offset = self._selected - self.PAGE_SIZE + 1
        self._update_content()

    def action_close_panel(self) -> None:
        self.remove_class("active")
        self._files = []
        try:
            self.app.query_one("#user-input", SmartInput).focus()
        except NoMatches:
            logger.debug("action_close_panel: #user-input not found, skipping focus")


class CommandApprovalPrompt(Widget):
    """Yes/no prompt asking the user to approve a command the agent wants to run.

    Shows the command, its LLM-generated description, a heads-up warning (only when
    a potential negative impact was identified), then Yes / No options, No first
    selected so that a stray Enter approves nothing. The command comes first so that
    the rest is in view, at the bottom of the chat, however long the command is.
    Up/Down moves the selection, Enter confirms, Esc declines.
    Posts a ``Decision`` message with the outcome, then only keeps the command
    (its first lines) and the answer.
    """

    DEFAULT_CSS = """
    CommandApprovalPrompt {
        height: auto;
        padding: 0 2;
        margin: 1 0;
        border-left: thick $ods-warning;
    }
    """

    BINDINGS = [
        Binding("up", "move_up", show=False),
        Binding("down", "move_down", show=False),
        Binding("enter", "confirm", show=False),
        Binding("escape", "decline", show=False),
    ]

    can_focus = True

    _OPTIONS = ("Yes", "No")
    _MAX_ANSWERED_LINES = 3

    class Decision(Message):
        """Posted when the user confirms a choice (``approved`` True for Yes)."""

        def __init__(self, approved: bool) -> None:
            self.approved = approved
            super().__init__()

    def __init__(self, command: str, description: str, heads_up: str = "") -> None:
        super().__init__()
        self._command = command
        self._description = description
        self._heads_up = heads_up
        self._selected = self._OPTIONS.index("No")
        self._resolved = False

    def compose(self) -> ComposeResult:
        yield _LinkedText(id="approval-prompt-content")

    def on_mount(self) -> None:
        self._refresh_content()

    def watch_has_focus(self, has_focus: bool) -> None:
        super().watch_has_focus(has_focus)
        if self.is_mounted:
            self._refresh_content()

    def _command_lines(self) -> list[str]:
        """The command, cut once answered when it is long (e.g. a notebook cell)."""
        lines = self._command.strip().splitlines()
        hidden = len(lines) - self._MAX_ANSWERED_LINES
        if self._resolved and hidden > 0:
            lines = [*lines[: self._MAX_ANSWERED_LINES], f"… {hidden} more lines"]
        return [
            f"[{theme['text_secondary']}]{escape(line)}[/{theme['text_secondary']}]"
            for line in lines
        ]

    def _refresh_content(self) -> None:
        lines = [*self._command_lines(), *(self._outcome() if self._resolved else self._question())]
        self.query_one("#approval-prompt-content", Static).update(
            Text.from_markup("\n".join(lines))
        )

    def _outcome(self) -> list[str]:
        if self._OPTIONS[self._selected] == "Yes":
            return [f"[bold {theme['tool_done']}]✓ Approved[/bold {theme['tool_done']}]"]
        return [f"[bold {theme['text_secondary']}]✗ Declined[/bold {theme['text_secondary']}]"]

    def _question(self) -> list[str]:
        lines = [
            f"[bold {theme['warning']}]Approval required[/bold {theme['warning']}]"
            f" — [{theme['text_primary']}]{_with_links(self._description)}[/{theme['text_primary']}]"
        ]
        if self._heads_up:
            lines.append(f"[{theme['warning']}]{escape(self._heads_up)}[/{theme['warning']}]")
        for idx, option in enumerate(self._OPTIONS):
            if idx == self._selected:
                lines.append(f"[bold {theme['accent']}]▸ {option}[/bold {theme['accent']}]")
            else:
                lines.append(f"  [{theme['text_secondary']}]{option}[/{theme['text_secondary']}]")
        hint = "↑↓ select  Enter confirm  Esc decline" if self.has_focus else "Tab to answer"
        lines.append(f"[dim {theme['text_secondary']}]{hint}[/dim {theme['text_secondary']}]")
        return lines

    def action_move_up(self) -> None:
        if not self._resolved and self._selected > 0:
            self._selected -= 1
            self._refresh_content()

    def action_move_down(self) -> None:
        if not self._resolved and self._selected < len(self._OPTIONS) - 1:
            self._selected += 1
            self._refresh_content()

    def action_confirm(self) -> None:
        if self._resolved:
            return
        self._resolved = True
        self._refresh_content()
        self.post_message(self.Decision(approved=self._selected == 0))

    def action_decline(self) -> None:
        if self._resolved:
            return
        self._selected = self._OPTIONS.index("No")
        self.action_confirm()


class ActivityLine(Static):
    """The live line saying what is going on right now (e.g. "Thinking"), with a
    spinner and how long it has taken.

    ``dismiss()`` removes it; ``finish()`` leaves a summary in its place.
    """

    DEFAULT_CSS = """
    ActivityLine {
        height: auto;
        padding: 0 0 0 3;
        margin: 1 0;
    }
    """

    def __init__(self, label: str) -> None:
        self._label = label
        self._start = time.monotonic()
        self._spin_idx = 0
        self._spin_timer: Timer | None = None
        self.live = True
        super().__init__(self._muted(_live(label, 0, self._start)))

    def on_mount(self) -> None:
        if self.live:
            self._spin_timer = self.set_interval(SPINNER_INTERVAL, self._tick)

    def _tick(self) -> None:
        self._spin_idx = (self._spin_idx + 1) % len(SPINNER)
        self.update(self._muted(_live(self._label, self._spin_idx, self._start)))

    @staticmethod
    def _muted(text: str) -> Text:
        return Text(text, style=f"dim {theme['text_muted']}")

    def dismiss(self) -> None:
        self.live = False
        self.remove()

    def finish(self, summary: str) -> None:
        self.live = False
        if self._spin_timer is not None:
            self._spin_timer.stop()
        self.update(self._muted(summary))


class PendingMessageBubble(Static):
    """Pinned indicator for a user message queued while the agent is busy.

    Stays visible (and unprocessed-looking) until the agent picks it up or
    the user cancels it via /cancel-all-messages or /cancel-message.
    """

    DEFAULT_CSS = """
    PendingMessageBubble {
        height: auto;
        padding: 0 2;
        margin-bottom: 1;
        background: $ods-surface-alt;
        border-left: thick $ods-text-muted;
    }
    """

    def __init__(self, markup: str) -> None:
        super().__init__(Text.from_markup(markup))


class PendingMessagePanel(Vertical):
    """Holds pinned PendingMessageBubble widgets between the chat and input bar.

    New bubbles are appended at the bottom, so the queue reads top-to-bottom
    in the order the messages were queued (and will be sent) — the same
    order as everything else in the conversation.
    """

    DEFAULT_CSS = """
    PendingMessagePanel {
        height: auto;
        max-height: 8;
        overflow-y: auto;
    }
    """

    def add_pending(self, text: str) -> "PendingMessageBubble":
        bubble = PendingMessageBubble(text)
        self.mount(bubble)
        return bubble


class MessagesContainer(ScrollableContainer):
    """Message-history scroller with a releasable bottom anchor.

    Delegates entirely to Textual's built-in scroll anchoring
    (``Widget.anchor()``): while armed, the compositor re-pins the view to
    the bottom on every layout pass (which is what actually solves the
    "reflow after an async Markdown update" problem — no polling timer
    needed). Any user-initiated scroll releases the anchor automatically;
    scrolling back down to the bottom re-arms it. See
    ``textual.widget.Widget.anchor``/``release_anchor``/``is_anchored``.
    """

    def on_mount(self) -> None:
        self.anchor()


class ChatPane(Widget):
    """Left pane: scrollable message history + input bar."""

    workspace_root: Path | None = None  # set once the agent's workspace is known

    def compose(self) -> ComposeResult:
        yield MessagesContainer(id="messages")
        yield PendingMessagePanel(id="pending-panel")
        with Vertical(id="input-bar"):
            yield CompletionPopup(id="completion-popup")
            yield AttachmentBar(id="attachment-bar")
            yield SmartInput(
                placeholder=INPUT_PLACEHOLDER,
                id="user-input",
            )
        with Horizontal(id="status-bar"):
            yield TipsBar()
        yield WorkspacePanel(id="workspace-panel")

    def _mount_in_messages(self, widget: Widget) -> None:
        """Mount *widget* in #messages, above the live line, if any: what the agent
        is doing now stays last.

        The view follows new content while Textual's scroll anchor is armed
        (see ``MessagesContainer``); a user who scrolled up keeps their
        position.
        """
        container = self.query_one("#messages", MessagesContainer)
        live = [line for line in container.query(ActivityLine) if line.live]
        container.mount(widget, before=live[0] if live else None)

    def add_message(self, role: str, content: str = "") -> MessageBubble:
        bubble = MessageBubble(role, content, workspace_root=self.workspace_root)
        self._mount_in_messages(bubble)
        return bubble

    def add_divider(self) -> None:
        divider = Static(Rule(style=theme["separator"]), classes="msg-divider")
        self._mount_in_messages(divider)

    def add_turn_status_bar(self) -> "TurnStatusBar":
        for existing in self.query(TurnStatusBar):
            existing.remove()
        bar = TurnStatusBar()
        self.query_one("#status-bar", Horizontal).mount(bar)
        return bar

    def clear_turn_status(self) -> None:
        """Remove any leftover turn-status bar.

        Called after ``/clear`` and ``/compact`` so a frozen bar
        from a now-discarded conversation doesn't linger — the context size
        it showed no longer describes anything real.
        """
        for existing in self.query(TurnStatusBar):
            existing.remove()
        self.query_one(TipsBar).update_context(0)

    def on_turn_status_bar_context_changed(self, message: TurnStatusBar.ContextChanged) -> None:
        self.query_one(TipsBar).update_context(message.tokens)

    def add_pending_message(self, text: str) -> "PendingMessageBubble":
        return self.query_one("#pending-panel", PendingMessagePanel).add_pending(text)

    def add_activity(self, label: str) -> "ActivityLine":
        line = ActivityLine(label)
        self._mount_in_messages(line)
        return line

    def add_ephemeral_block(self, communication: str, label: str, summary: str) -> "ToolCallBlock":
        widget = ToolCallBlock(communication, label, summary)
        self._mount_in_messages(widget)
        return widget

    def add_task_block(self, communication: str, task_summaries: list[str]) -> "ToolCallBlock":
        widget = ToolCallBlock(communication, "", "", task_summaries=task_summaries)
        self._mount_in_messages(widget)
        return widget

    def show_workspace_panel(self, files: list[str]) -> None:
        self.query_one("#workspace-panel", WorkspacePanel).show_files(files)

    def show_approval_prompt(
        self, command: str, description: str, heads_up: str
    ) -> "CommandApprovalPrompt":
        """Ask for approval. The keyboard stays with the user while they are typing,
        so that a key meant for their message can't answer."""
        widget = CommandApprovalPrompt(command, description, heads_up)
        self._mount_in_messages(widget)
        if not self.query_one("#user-input", SmartInput).value:
            widget.focus()
        return widget

    def focus_approval_prompt(self) -> None:
        """Give the keyboard to the approval prompt on screen, the last one."""
        self.query(CommandApprovalPrompt).last().focus()

    def show_attachment(self, label: str) -> None:
        self.query_one("#attachment-bar", AttachmentBar).show_pill(label)

    def hide_attachment(self) -> None:
        self.query_one("#attachment-bar", AttachmentBar).hide()

    def clear_messages(self) -> None:
        self.query_one("#messages", ScrollableContainer).remove_children()


class ToolCallBlock(Static):
    """Ephemeral status block: optional communication line + tool status line(s).

    Shows blue while the tool is running; call ``set_done()`` to turn green.
    Call ``dismiss()`` to remove from the DOM entirely.
    For ``task``, pass ``task_summaries`` to get one status line per worker.
    Worker rows can be individually marked done (green ✓) or error (red ✗).

    When both ``label`` and ``summary`` are empty the block is
    *communication-only* (used for hidden ``show_tool_call=False`` tools): the
    narration is the whole block — spinner-prefixed while running, plain text
    once finished — and no tool-status line ever appears.
    """

    DEFAULT_CSS = """
    ToolCallBlock {
        height: auto;
        padding: 0 0 0 3;
        margin: 1 0;
    }
    /* Consecutive updates sit on consecutive lines; other items keep their gap. */
    ToolCallBlock.-update {
        margin: 0;
    }
    """

    def __init__(
        self,
        communication: str,
        label: str,
        summary: str,
        task_summaries: list[str] | None = None,
    ) -> None:
        self._communication: str | None = communication
        self._label = label
        self._summary = summary
        self._task_summaries = task_summaries or []
        # Per-worker three-state status: "running" | "done" | "error"
        self._task_statuses: list[str] = ["running"] * len(self._task_summaries)
        # Current tool name / activity string shown inline for running workers.
        self._task_activities: list[str] = [""] * len(self._task_summaries)
        self._done = False
        self._error = False
        self._start = time.monotonic()
        self._spin_idx = 0
        self._spin_timer: Timer | None = None
        super().__init__(self._markup(), classes="-update" if self._is_update() else None)

    def on_mount(self) -> None:
        if not self._done:
            self._spin_timer = self.set_interval(SPINNER_INTERVAL, self._tick)

    def _tick(self) -> None:
        self._spin_idx = (self._spin_idx + 1) % len(SPINNER)
        self._refresh()

    def _status_markup(self, text: str, done: bool | None = None) -> str:
        safe_text = escape(text)
        if self._error:
            return f"[bold {theme['error']}]✗ {safe_text}: failed[/bold {theme['error']}]"
        is_done = self._done if done is None else done
        if is_done:
            return f"[bold {theme['tool_done']}]{safe_text}[/bold {theme['tool_done']}]"
        live = _live(safe_text, self._spin_idx, self._start)
        return f"[bold {theme['tool_running']}]{live}[/bold {theme['tool_running']}]"

    def _task_status_markup(self, text: str, status: str, prefix: str = "") -> str:
        """Return markup for a single worker row based on its status.

        ``prefix`` is placed inside the bold/colour span so it inherits the
        row's status colour (running/done/error)."""
        safe_text = escape(text)
        if status == "error":
            return f"[bold {theme['error']}]{prefix}✗ {safe_text}[/bold {theme['error']}]"
        if status == "done":
            return f"[bold {theme['tool_done']}]{prefix}✓ {safe_text}[/bold {theme['tool_done']}]"
        spin = SPINNER[self._spin_idx]
        return f"[bold {theme['tool_running']}]{prefix}{spin} {safe_text}[/bold {theme['tool_running']}]"

    def _is_update(self) -> bool:
        """True for a communication-only block: an update, with no tool status."""
        return not (self._task_summaries or self._label or self._summary)

    def _refresh(self) -> None:
        self.update(self._markup())

    def _markup(self) -> Text:
        lines: list[str] = []
        if self._task_summaries:
            all_terminal = all(s != "running" for s in self._task_statuses)
            if self._communication:
                lines.append(escape(self._communication))
                lines.append("")
            count = len(self._task_summaries)
            header = f"{count} worker{'s' if count > 1 else ''}"
            lines.append(self._status_markup(header, done=self._done or all_terminal))
            for i, s in enumerate(self._task_summaries):
                if self._done:
                    # Force-done: keep terminal rows as-is; promote any still-running row to
                    # "error" if the block itself errored, otherwise to "done".
                    cur = self._task_statuses[i]
                    if cur == "running":
                        st = "error" if self._error else "done"
                    else:
                        st = cur
                else:
                    st = self._task_statuses[i]
                activity = self._task_activities[i] if i < len(self._task_activities) else ""
                label = f"Worker {i + 1} — {activity if activity and st == 'running' else s}"
                display = self._task_status_markup(label, st, prefix="  └─ ")
                lines.append(display)
        else:
            display = self._summary if self._summary else self._label
            if self._communication and display:
                lines.append(escape(self._communication))
                lines.append("")  # blank line so the gap matches the inter-block margin
                lines.append(self._status_markup(display))
            elif self._communication:
                # Communication-only block (hidden tool): the narration is the
                # whole block — spinner while running, plain text once done.
                if self._done and not self._error:
                    lines.append(escape(self._communication))
                else:
                    lines.append(self._status_markup(self._communication))
            else:
                lines.append(self._status_markup(display))
        return Text.from_markup("\n".join(lines))

    def _stop_spinner(self) -> None:
        """Stop the spinner timer (called when all workers reach a terminal state)."""
        if self._spin_timer is not None:
            self._spin_timer.stop()
            self._spin_timer = None

    def mark_task_done(self, idx: int) -> None:
        if 0 <= idx < len(self._task_statuses):
            self._task_statuses[idx] = "done"
            if idx < len(self._task_activities):
                self._task_activities[idx] = ""
        if all(s != "running" for s in self._task_statuses):
            self._stop_spinner()
            self._done = True
        self._refresh()

    def mark_task_error(self, idx: int) -> None:
        if 0 <= idx < len(self._task_statuses):
            self._task_statuses[idx] = "error"
            if idx < len(self._task_activities):
                self._task_activities[idx] = ""
        if all(s != "running" for s in self._task_statuses):
            self._stop_spinner()
            self._done = True
        self._refresh()

    def update_task_activity(self, idx: int, activity: str) -> None:
        """Update the inline activity label for a running worker row."""
        if 0 <= idx < len(self._task_activities) and self._task_statuses[idx] == "running":
            if self._task_activities[idx] == activity:
                return
            self._task_activities[idx] = activity
            self._refresh()

    def set_communication(self, text: str | None) -> None:
        """Update the communication line while the tool's args are still streaming."""
        self._communication = text
        self._refresh()

    def upgrade(self, label: str, summary: str) -> None:
        """Replace the generic pending label with the real tool label/summary once tool_call fires."""
        self._label = label
        self._summary = summary
        self.set_class(self._is_update(), "-update")
        self._refresh()

    def set_done(self) -> None:
        self._done = True
        self._stop_spinner()
        self._refresh()

    def set_error(self) -> None:
        self._error = True
        self._done = True
        self._stop_spinner()
        self._refresh()

    def on_unmount(self) -> None:
        self._stop_spinner()

    def dismiss(self) -> None:
        self.remove()
