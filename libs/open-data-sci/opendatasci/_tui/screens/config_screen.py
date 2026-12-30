"""ConfigScreen — the navigable panel behind /config (alias /settings) and /models.

A ``ModalScreen`` pushed on top of the running app: the chat screen underneath stays mounted and
keeps receiving controller-driven updates while this is up, so nothing needs
pausing/buffering for background messages to survive the panel being open.

Navigation: Up/Down move the highlight within a level, skipping section
headers. Enter, Right and mouse click select the highlighted row: a section
opens, an on/off setting flips, a setting with a list of choices opens the
list, and any other setting is edited in its row (see ``ConfigLeaf.kind``).
In a row's edit, Enter sets the value and Escape puts the original back.
Left and Escape both move up one level; only at the root of the tree does
Escape instead leave the whole panel, asking to save first if anything
changed. Nothing is applied until then.
"""

import shlex
import sys
from pathlib import Path
from typing import Awaitable, Callable

from rich.markup import escape
from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Input, ListItem, ListView, OptionList, Static
from textual.widgets.option_list import Option

from opendatasci._tui.config.config_tree import (
    ConfigLeaf,
    ConfigNode,
    ConfigOption,
    diff_values,
    stage,
)
from opendatasci._tui.style.theme import active as theme
from opendatasci.entities.mcp import MCPAudience, MCPServerSpec, MCPTransport
from opendatasci.entities.modes import AgentMode
from opendatasci.integrations.desktop import load_named_mcp_servers
from opendatasci.tools.mcp import check_mcp_server
from opendatasci.tools.modes import MODE_SPECS

_SAVE = "Save changes"
_DISCARD = "Discard changes"
_KEEP_EDITING = "Keep editing"

_MCP_TEXT_MODES = ("mcp_load_path",)
# Every mode under the MCP server list: adding a server (from a file or
# manually) or a server's own page — Back/Escape from any of these returns to
# the list rather than stepping back one field at a time.
_MCP_WIZARD_MODES = (*_MCP_TEXT_MODES, "mcp_load_select", "mcp_manual_form", "mcp_server")
_MCP_TRANSPORT_LABELS = {
    MCPTransport.HTTP: "HTTP (Streamable, recommended)",
    MCPTransport.SSE: "SSE (Server-Sent Events, legacy)",
    MCPTransport.STDIO: "Command (runs on this computer, outside the sandbox)",
}


def _hint_chip(key: str, label: str) -> str:
    """A small "key + label" hint chip, styled like the footer's key hints."""
    chip_style = f"{theme['text_primary']} on {theme['separator']}"
    return f"[{chip_style}] {key} [/{chip_style}]  [{theme['text_muted']}]{label}[/{theme['text_muted']}]"


def _hint_bar(pairs: list[tuple[str, str]]) -> str:
    return "    ".join(_hint_chip(key, label) for key, label in pairs)


class _NavigateBack(Message):
    pass


class _RequestClose(Message):
    pass


class _FormNavUp(Message):
    pass


class _FormNavDown(Message):
    pass


class _McpTransportToggled(Message):
    def __init__(self, transport: MCPTransport) -> None:
        self.transport = transport
        super().__init__()


class _McpFormSubmit(Message):
    pass


class _MCPTestResultModal(ModalScreen[None]):
    """A small pop-up reporting the outcome of testing an MCP server connection."""

    DEFAULT_CSS = """
    _MCPTestResultModal {
        align: center middle;
    }
    _MCPTestResultModal > Static {
        width: auto;
        max-width: 70;
        border: round $ods-accent;
        background: $ods-surface;
        padding: 1 3;
    }
    """
    BINDINGS = [
        Binding("escape", "dismiss_modal", show=False),
        Binding("enter", "dismiss_modal", show=False),
    ]

    def __init__(self, message: str) -> None:
        super().__init__()
        self._message = message

    def compose(self) -> ComposeResult:
        yield Static(self._message)

    def action_dismiss_modal(self) -> None:
        self.dismiss()

    def on_click(self) -> None:
        self.dismiss()


class _ConfigOptionList(OptionList):
    BINDINGS = [
        Binding("left", "go_back", show=False),
        Binding("right", "select", show=False),
        Binding("escape", "request_close", show=False),
    ]

    def action_go_back(self) -> None:
        self.post_message(_NavigateBack())

    def action_request_close(self) -> None:
        self.post_message(_RequestClose())


class _ConfigList(ListView):
    """A level's rows. Up/Down skip the section headers (disabled rows)."""

    BINDINGS = [
        Binding("left", "go_back", show=False),
        Binding("right", "select_cursor", show=False),
        Binding("escape", "request_close", show=False),
    ]

    def action_go_back(self) -> None:
        self.post_message(_NavigateBack())

    def action_request_close(self) -> None:
        self.post_message(_RequestClose())


class _Row(ListItem):
    def __init__(self, node: ConfigNode, markup: str) -> None:
        super().__init__(Static(markup), disabled=node.header)
        self.node = node

    def show(self, markup: str) -> None:
        self.query_one(Static).update(markup)


class _EditCancelled(Message):
    pass


class _CycleSet(Message):
    def __init__(self, value: str) -> None:
        self.value = value
        super().__init__()


# A row's edit keeps Up/Down, so the highlight can't leave the row mid-edit.
_EDIT_BINDINGS = [
    Binding("escape", "cancel_edit", show=False),
    Binding("up", "stay", show=False),
    Binding("down", "stay", show=False),
]


class _RowInput(Input):
    """A typed value edited in its row; Enter submits, Escape cancels."""

    BINDINGS = [*_EDIT_BINDINGS]

    def action_cancel_edit(self) -> None:
        self.post_message(_EditCancelled())

    def action_stay(self) -> None:
        pass


def _step(options: list[ConfigOption], value: str, delta: int) -> str:
    """The option *delta* places from *value*, wrapping around."""
    values = [option.value for option in options]
    index = values.index(value) if value in values else -delta
    return values[(index + delta) % len(values)]


class _RowCycle(Static, can_focus=True):
    """A value stepped through *options* in its row: Left/Right step, Enter
    sets, Escape cancels."""

    BINDINGS = [
        *_EDIT_BINDINGS,
        Binding("left", "step(-1)", show=False),
        Binding("right", "step(1)", show=False),
        Binding("enter", "set", show=False),
    ]

    def __init__(self, options: list[ConfigOption], value: str) -> None:
        self._options = options
        self.value = value
        super().__init__(self._markup())

    def _markup(self) -> str:
        label = next((o.label for o in self._options if o.value == self.value), self.value)
        return f"‹ {escape(label)} ›"

    def action_step(self, delta: int) -> None:
        self.value = _step(self._options, self.value, delta)
        self.update(self._markup())

    def action_set(self) -> None:
        self.post_message(_CycleSet(self.value))

    def action_cancel_edit(self) -> None:
        self.post_message(_EditCancelled())

    def action_stay(self) -> None:
        pass


class _ConfigTextInput(Input):
    BINDINGS = [
        Binding("left", "go_back", show=False),
        Binding("escape", "request_close", show=False),
        Binding("up", "form_nav_up", show=False),
        Binding("down", "form_nav_down", show=False),
    ]

    def action_go_back(self) -> None:
        self.post_message(_NavigateBack())

    def action_request_close(self) -> None:
        self.post_message(_RequestClose())

    def action_form_nav_up(self) -> None:
        self.post_message(_FormNavUp())

    def action_form_nav_down(self) -> None:
        self.post_message(_FormNavDown())


class _ToggleSelectAll(Message):
    pass


class _McpSelectOptionList(_ConfigOptionList):
    BINDINGS = [Binding("ctrl+a", "toggle_all", show=False)]

    def action_toggle_all(self) -> None:
        self.post_message(_ToggleSelectAll())


class _MCPTransportField(Static, can_focus=True):
    """Focusable, non-Input row that cycles the transports with Enter.

    Lives inside the "Add manually" form alongside plain ``Input`` fields —
    Up/Down/Left/Escape mirror ``_ConfigTextInput`` so the whole form
    navigates uniformly regardless of which row is focused.
    """

    DEFAULT_CSS = """
    _MCPTransportField {
        padding: 0 1;
    }
    _MCPTransportField:focus {
        background: $ods-surface-alt;
    }
    """
    BINDINGS = [
        Binding("enter", "toggle_transport", show=False),
        Binding("left", "go_back", show=False),
        Binding("escape", "request_close", show=False),
        Binding("up", "form_nav_up", show=False),
        Binding("down", "form_nav_down", show=False),
    ]

    def __init__(self, transport: MCPTransport, id: str | None = None) -> None:
        super().__init__(id=id)
        self.transport = transport
        self._refresh()

    def _refresh(self) -> None:
        self.update(f"‹ {_MCP_TRANSPORT_LABELS[self.transport]} ›")

    def action_toggle_transport(self) -> None:
        transports = list(MCPTransport)
        self.transport = transports[(transports.index(self.transport) + 1) % len(transports)]
        self._refresh()
        self.post_message(_McpTransportToggled(self.transport))

    def action_go_back(self) -> None:
        self.post_message(_NavigateBack())

    def action_request_close(self) -> None:
        self.post_message(_RequestClose())

    def action_form_nav_up(self) -> None:
        self.post_message(_FormNavUp())

    def action_form_nav_down(self) -> None:
        self.post_message(_FormNavDown())


class _MCPFormAction(Static, can_focus=True):
    """The "Add server" trigger row at the bottom of the manual-add form."""

    DEFAULT_CSS = """
    _MCPFormAction {
        padding: 0 1;
    }
    _MCPFormAction:focus {
        background: $ods-surface-alt;
    }
    """
    BINDINGS = [
        Binding("enter", "submit", show=False),
        Binding("left", "go_back", show=False),
        Binding("escape", "request_close", show=False),
        Binding("up", "form_nav_up", show=False),
    ]

    def action_submit(self) -> None:
        self.post_message(_McpFormSubmit())

    def action_go_back(self) -> None:
        self.post_message(_NavigateBack())

    def action_request_close(self) -> None:
        self.post_message(_RequestClose())

    def action_form_nav_up(self) -> None:
        self.post_message(_FormNavUp())


_AUDIENCE_LABELS = {
    MCPAudience.AGENT: "Agent",
    MCPAudience.WORKERS: "Workers",
    MCPAudience.ALL: "Agent and workers",
}


def _audience(server: MCPServerSpec) -> str:
    """ " · for: <who>" when *server* is not for the agent only, the default."""
    if server.available_to is MCPAudience.AGENT:
        return ""
    return f" · for: {_AUDIENCE_LABELS[server.available_to]}"


def _modes_off(server: MCPServerSpec) -> str:
    """ " · not in: <modes>" for the modes *server* is off in; empty when it is in all."""
    off = [spec.label for mode, spec in MODE_SPECS.items() if mode not in server.modes]
    return f" · not in: {', '.join(off)}" if off else ""


class ConfigScreen(ModalScreen[None]):
    """Tree-navigable settings panel; staged changes are applied on leaving, if saved."""

    DEFAULT_CSS = """
    ConfigScreen {
        align: center middle;
    }
    ConfigScreen > Vertical {
        width: 78;
        height: auto;
        max-height: 80%;
        border: round $ods-accent;
        background: $ods-surface;
    }
    ConfigScreen #config-breadcrumb {
        background: $ods-surface-alt;
        border-bottom: solid $ods-separator;
        padding: 1 3;
    }
    ConfigScreen #config-body {
        padding: 1 3;
    }
    ConfigScreen OptionList, ConfigScreen ListView {
        height: auto;
        max-height: 16;
        margin-bottom: 1;
    }
    ConfigScreen ListItem {
        layout: horizontal;
        height: auto;
        padding: 0 1;
    }
    ConfigScreen ListItem > Static {
        width: auto;
    }
    ConfigScreen ListItem > Input, ConfigScreen ListItem > Input:focus {
        width: 1fr;
        height: 1;
        border: none;
        padding: 0;
        margin-left: 2;
    }
    ConfigScreen ListItem > _RowCycle {
        margin-left: 2;
    }
    ConfigScreen .config-description {
        color: $ods-text-muted;
        margin-bottom: 1;
    }
    ConfigScreen .mcp-form-label {
        color: $ods-text-muted;
        margin-top: 1;
    }
    ConfigScreen .mcp-form-label:first-child {
        margin-top: 0;
    }
    ConfigScreen .mcp-header-row {
        height: auto;
    }
    ConfigScreen .mcp-header-row > Input {
        width: 1fr;
    }
    ConfigScreen .mcp-header-row > Input:first-of-type {
        margin-right: 1;
    }
    """

    def __init__(
        self,
        root: ConfigNode,
        initial_values: dict[str, str],
        start_path: list[str],
        on_apply: Callable[[dict[str, str], list[MCPServerSpec] | None], Awaitable[str | None]],
        initial_mcp_servers: list[MCPServerSpec] | None = None,
    ) -> None:
        super().__init__()
        self._root = root
        self._initial_values = dict(initial_values)
        self._staged = dict(initial_values)
        self._on_apply = on_apply
        self._path: list[ConfigNode] = self._resolve_path(root, start_path)
        self._cursor_by_path: dict[tuple[str, ...], int] = {}
        self._mode: str = "browse"
        # The row being edited in place, and its editor, while one is open.
        self._edited_row: _Row | None = None
        self._editor: _RowInput | _RowCycle | None = None
        self._error: str = ""
        self._status: str = ""
        # MCP servers editor state — kept outside ``_staged`` since it's a
        # list of server specs, not a scalar field.
        self._initial_mcp_servers: list[MCPServerSpec] = list(initial_mcp_servers or [])
        self._mcp_servers: list[MCPServerSpec] = list(initial_mcp_servers or [])
        self._mcp_candidates: list[MCPServerSpec] = []
        self._mcp_selected: set[int] = set()
        self._mcp_select_cursor: int = 0
        # The server whose page (its modes, and removing it) is open.
        self._mcp_server_index: int = 0
        self._mcp_checking: bool = False
        # Fields staged live from the manual-add form (name, url, transport,
        # headers all shown at once) before the final connectivity check.
        self._mcp_pending_name: str | None = None
        self._mcp_pending_address: str | None = None
        self._mcp_pending_transport: MCPTransport = MCPTransport.HTTP
        # Header rows in the manual-add form: a list of [name, value] pairs,
        # always ending in one blank row for the user to fill in next (see
        # ``_on_header_field_changed``).
        self._mcp_pending_headers: list[list[str]] = [["", ""]]

    @staticmethod
    def _resolve_path(root: ConfigNode, start_path: list[str]) -> list[ConfigNode]:
        path = [root]
        node = root
        for key in start_path:
            match = next((c for c in node.children if c.key == key), None)
            if match is None:
                break
            path.append(match)
            node = match
        return path

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(id="config-breadcrumb")
            yield Vertical(id="config-body")

    async def on_mount(self) -> None:
        await self._render_level()

    # ── Rendering ──────────────────────────────────────────────────────────

    def _path_key(self) -> tuple[str, ...]:
        return tuple(n.key for n in self._path)

    def _breadcrumb_text(self) -> None:
        crumbs = " › ".join(n.label for n in self._path)
        if isinstance(self._editor, _RowCycle):
            hint = _hint_bar([("←→", "change"), ("Enter", "set"), ("Esc", "cancel")])
        elif self._editor is not None:
            hint = _hint_bar([("Enter", "set"), ("Esc", "cancel")])
        elif self._mode == "confirm":
            hint = _hint_bar([("↑↓", "move"), ("Enter", "select"), ("Esc", "keep editing")])
        elif self._mode == "mcp_list":
            hint = _hint_bar(
                [("↑↓", "move"), ("Enter", "open/choose"), ("←", "back"), ("Esc", "close")]
            )
        elif self._mode == "mcp_server":
            hint = _hint_bar([("↑↓", "move"), ("Enter", "toggle/remove"), ("←/Esc", "back")])
        elif self._mode == "mcp_load_select":
            hint = _hint_bar(
                [
                    ("↑↓", "move"),
                    ("Enter", "toggle"),
                    ("Ctrl+A", "select/clear all"),
                    ("←", "cancel"),
                ]
            )
        elif self._mode == "mcp_manual_form":
            hint = _hint_bar(
                [("↑↓", "move field"), ("Enter", "next/toggle/add"), ("←/Esc", "cancel")]
            )
        elif self._mode in _MCP_TEXT_MODES:
            hint = _hint_bar([("Enter", "continue"), ("←/Esc", "cancel")])
        else:
            hint = _hint_bar(
                [("↑↓", "move"), ("Enter/→", "select"), ("←", "back"), ("Esc", "close")]
            )
        lines = [
            f"[bold {theme['accent']}]{escape(crumbs)}[/bold {theme['accent']}]",
            hint,
        ]
        if self._error:
            lines.append(f"[{theme['error']}]{escape(self._error)}[/{theme['error']}]")
        elif self._status:
            lines.append(f"[{theme['text_muted']}]{escape(self._status)}[/{theme['text_muted']}]")
        self.query_one("#config-breadcrumb", Static).update("\n".join(lines))

    async def _clear_body(self) -> None:
        # Must be awaited: mounting new widgets with fixed IDs (as every
        # ``_render_*`` method below does) before the previous same-ID
        # widgets have finished being removed raises Textual's DuplicateIds.
        await self.query_one("#config-body", Vertical).remove_children()

    async def _render_level(self, error: str = "") -> None:
        self._error = error
        self._mode = "browse"
        node = self._path[-1]
        self._breadcrumb_text()
        await self._clear_body()
        body = self.query_one("#config-body", Vertical)

        if node.children:
            if node.description:
                body.mount(Static(escape(node.description), classes="config-description"))
            rows = [
                _Row(
                    child,
                    self._section_header_label(child) if child.header else self._child_label(child),
                )
                for child in node.children
            ]
            default_highlight = next(
                (i for i, child in enumerate(node.children) if not child.header), 0
            )
            row_list = _ConfigList(
                *rows, initial_index=self._cursor_by_path.get(self._path_key(), default_highlight)
            )
            await body.mount(row_list)
            row_list.focus()
            return

        assert node.leaf is not None
        leaf = node.leaf
        if leaf.kind == "mcp_servers":
            await self._render_mcp_list()
            return

        options = []
        current = self._staged.get(leaf.field)
        current_index = 0
        for i, choice in enumerate(leaf.options(self._staged)):
            marker = "●" if choice.value == current else "○"
            options.append(Option(f"{marker} {choice.label}", id=choice.value))
            if choice.value == current:
                current_index = i
        option_list = _ConfigOptionList(*options)
        body.mount(option_list)
        option_list.highlighted = self._cursor_by_path.get(self._path_key(), current_index)
        option_list.focus()

    def _section_header_label(self, child: ConfigNode) -> str:
        return f"[bold {theme['text_muted']}]{escape(child.label)}[/bold {theme['text_muted']}]"

    def _child_label(self, child: ConfigNode) -> str:
        if child.leaf is not None and child.leaf.kind == "mcp_servers":
            count = len(self._mcp_servers)
            suffix = f"{count} server{'s' if count != 1 else ''}" if count else "none configured"
            return f"{child.label}  [dim]({suffix})[/dim]"
        if child.leaf is not None:
            value = self._staged.get(child.leaf.field, "")
            if value and child.leaf.secret:
                value = "set"
            value = next(
                (o.label for o in child.leaf.static_options or [] if o.value == value), value
            )
            return f"{child.label}  [dim]({escape(value)})[/dim]" if value else child.label
        return child.label

    # ── MCP servers editor ──────────────────────────────────────────────────

    async def _render_mcp_list(self) -> None:
        self._mode = "mcp_list"
        self._error = ""
        self._breadcrumb_text()
        await self._clear_body()
        body = self.query_one("#config-body", Vertical)
        options = [
            Option(
                f"{escape(server.name)} — {escape(server.address)} "
                f"[dim]({server.transport.value}){_audience(server)}{_modes_off(server)}[/dim]",
                id=f"server:{idx}",
            )
            for idx, server in enumerate(self._mcp_servers)
        ]
        options.append(Option("+ Load from config file", id="mcp_load"))
        options.append(Option("+ Add manually", id="mcp_manual"))
        option_list = _ConfigOptionList(*options)
        body.mount(option_list)
        option_list.highlighted = self._cursor_by_path.get((*self._path_key(), "mcp_list"), 0)
        option_list.focus()

    async def _render_mcp_server(self, highlighted: int = 0) -> None:
        """A server's page: who it is for, the modes it is enabled in, and removing it."""
        self._mode = "mcp_server"
        self._breadcrumb_text()
        await self._clear_body()
        body = self.query_one("#config-body", Vertical)
        server = self._mcp_servers[self._mcp_server_index]
        options = [Option(f"Available to: {_AUDIENCE_LABELS[server.available_to]}", id="audience")]
        options += [
            Option(f"{'[x]' if mode in server.modes else '[ ]'} {spec.label}", id=f"mode:{mode}")
            for mode, spec in MODE_SPECS.items()
        ]
        options.append(Option("✕ Remove server", id="remove"))
        option_list = _ConfigOptionList(*options)
        body.mount(option_list)
        option_list.highlighted = highlighted
        option_list.focus()

    async def _render_mcp_load_path(self) -> None:
        self._mode = "mcp_load_path"
        self._breadcrumb_text()
        await self._clear_body()
        body = self.query_one("#config-body", Vertical)
        text_input = _ConfigTextInput(placeholder="Path to mcp.json")
        body.mount(text_input)
        text_input.focus()

    def _mcp_form_field_ids(self) -> list[str]:
        """Focus order for the "Add manually" form — Up/Down cycle through these.

        The header rows are dynamic (one per staged name/value pair, plus a
        trailing blank one), so this can't be a fixed tuple.
        """
        ids = ["mcp-form-name", "mcp-form-address", "mcp-form-transport"]
        for i in range(len(self._mcp_pending_headers)):
            ids.append(f"mcp-form-header-name-{i}")
            ids.append(f"mcp-form-header-value-{i}")
        ids.append("mcp-form-action")
        return ids

    async def _render_mcp_manual_form(self) -> None:
        """The "Add manually" form — name, URL, transport and headers all on
        one screen at once, navigated with Up/Down between fields."""
        self._mode = "mcp_manual_form"
        self._breadcrumb_text()
        field_ids = self._mcp_form_field_ids()
        focused = self.focused
        refocus_id = focused.id if focused is not None and focused.id in field_ids else None
        await self._clear_body()
        body = self.query_one("#config-body", Vertical)
        body.mount(Static("Server name", classes="mcp-form-label"))
        body.mount(
            _ConfigTextInput(
                value=self._mcp_pending_name or "",
                placeholder="e.g. my-server",
                id="mcp-form-name",
            )
        )
        runs_command = self._mcp_pending_transport is MCPTransport.STDIO
        body.mount(Static("Command" if runs_command else "Server URL", classes="mcp-form-label"))
        body.mount(
            _ConfigTextInput(
                value=self._mcp_pending_address or "",
                placeholder="npx -y some-mcp-server" if runs_command else "https://…",
                id="mcp-form-address",
            )
        )
        body.mount(Static("Transport", classes="mcp-form-label"))
        body.mount(_MCPTransportField(self._mcp_pending_transport, id="mcp-form-transport"))
        pairs_label = "Environment variables" if runs_command else "Headers"
        body.mount(Static(f"{pairs_label} (optional)", classes="mcp-form-label"))
        for i in range(len(self._mcp_pending_headers)):
            # Awaited so that its inputs are there to be focused.
            await body.mount(self._mcp_header_row(i))
        action_label = "Checking connection…" if self._mcp_checking else "Add MCP server"
        body.mount(_MCPFormAction(action_label, id="mcp-form-action"))
        # Re-rendering to reflect a "checking..." state must keep focus where
        # the user left it (e.g. on the Add button) rather than yanking it
        # back to the name field every time.
        self.query_one(f"#{refocus_id or 'mcp-form-name'}").focus()

    def _mcp_header_row(self, i: int) -> Horizontal:
        """The form's inputs for the *i*-th header, or environment variable."""
        runs_command = self._mcp_pending_transport is MCPTransport.STDIO
        name, value = self._mcp_pending_headers[i]
        return Horizontal(
            _ConfigTextInput(
                value=name,
                placeholder=f"{'Variable' if runs_command else 'Header'} name",
                id=f"mcp-form-header-name-{i}",
            ),
            _ConfigTextInput(value=value, placeholder="Value", id=f"mcp-form-header-value-{i}"),
            classes="mcp-header-row",
        )

    def _move_form_focus(self, delta: int) -> None:
        if self._mode != "mcp_manual_form":
            return
        focused = self.focused
        field_ids = self._mcp_form_field_ids()
        if focused is None or focused.id not in field_ids:
            return
        new_idx = field_ids.index(focused.id) + delta
        if 0 <= new_idx < len(field_ids):
            self.query_one(f"#{field_ids[new_idx]}").focus()

    async def _render_mcp_load_select(self) -> None:
        self._mode = "mcp_load_select"
        self._breadcrumb_text()
        await self._clear_body()
        body = self.query_one("#config-body", Vertical)
        options = []
        for idx, server in enumerate(self._mcp_candidates):
            marker = "[x]" if idx in self._mcp_selected else "[ ]"
            options.append(
                Option(
                    f"{marker} {escape(server.name)} — {escape(server.address)}", id=f"cand:{idx}"
                )
            )
        options.append(
            Option(f"✔ Add selected ({len(self._mcp_selected)})", id="confirm_selection")
        )
        option_list = _McpSelectOptionList(*options)
        body.mount(option_list)
        option_list.highlighted = self._mcp_select_cursor
        option_list.focus()

    def _upsert_mcp_server(self, server: MCPServerSpec) -> None:
        for idx, existing in enumerate(self._mcp_servers):
            if existing.identity == server.identity:
                self._mcp_servers[idx] = server
                return
        self._mcp_servers.append(server)

    def _reset_mcp_transient_state(self) -> None:
        self._mcp_candidates = []
        self._mcp_selected = set()
        self._mcp_select_cursor = 0
        self._mcp_checking = False
        self._status = ""
        self._mcp_pending_name = None
        self._mcp_pending_address = None
        self._mcp_pending_transport = MCPTransport.HTTP
        self._mcp_pending_headers = [["", ""]]

    async def _handle_mcp_load_path_submit(self, value: str) -> None:
        if not value:
            await self._render_mcp_list()
            return
        try:
            candidates = load_named_mcp_servers(Path(value))
        except Exception as exc:
            self._error = f"Couldn't read {value}: {exc}"
            await self._render_mcp_load_path()
            return
        if not candidates:
            self._error = f"No MCP servers found in {value}"
            await self._render_mcp_load_path()
            return
        self._error = ""
        self._mcp_candidates = candidates
        self._mcp_selected = set()
        self._mcp_select_cursor = 0
        await self._render_mcp_load_select()

    @on(_McpFormSubmit)
    async def _on_mcp_form_submit(self, event: _McpFormSubmit) -> None:
        event.stop()
        self._submit_mcp_form()

    @work
    async def _submit_mcp_form(self) -> None:
        # ``push_screen_wait`` (used below to show the connection-result
        # pop-up and block until it's dismissed) only works from a worker —
        # hence this being a separate ``@work`` method rather than living
        # directly in the ``_McpFormSubmit`` handler.
        if self._mode != "mcp_manual_form" or self._mcp_checking:
            return
        name = (self._mcp_pending_name or "").strip()
        address = (self._mcp_pending_address or "").strip()
        runs_command = self._mcp_pending_transport is MCPTransport.STDIO
        if not name or not address:
            self._error = f"Server name and {'command' if runs_command else 'URL'} are required"
            await self._render_mcp_manual_form()
            return
        headers: dict[str, str] = {}
        for header_name, header_value in self._mcp_pending_headers:
            header_name, header_value = header_name.strip(), header_value.strip()
            if not header_name and not header_value:
                continue
            if not header_name or not header_value:
                kind = "variable" if runs_command else "header"
                self._error = f"Each {kind} needs both a name and a value"
                await self._render_mcp_manual_form()
                return
            headers[header_name] = header_value

        if runs_command:
            try:
                # Backslashes are part of a path on Windows, and escapes elsewhere.
                command, *args = shlex.split(address, posix=sys.platform != "win32")
            except ValueError as exc:
                self._error = f"The command can't be read: {exc}"
                await self._render_mcp_manual_form()
                return
            server = MCPServerSpec(
                name=name, transport=MCPTransport.STDIO, command=command, args=args, env=headers
            )
        else:
            server = MCPServerSpec(
                name=name, url=address, transport=self._mcp_pending_transport, headers=headers
            )
        self._error = ""
        self._status = "Checking connection…"
        self._mcp_checking = True
        await self._render_mcp_manual_form()
        try:
            await check_mcp_server(server)
        except Exception as exc:
            if self._mode != "mcp_manual_form" or not self._mcp_checking:
                return  # user navigated away while the check was in flight
            self._mcp_checking = False
            self._status = ""
            # What a command printed as it failed is what helps to fix it.
            reason = f"\n{exc}" if runs_command else ""
            await self.app.push_screen_wait(
                _MCPTestResultModal(escape(f"Failed to connect to server: {address}{reason}"))
            )
            await self._render_mcp_manual_form()
            return

        if self._mode != "mcp_manual_form" or not self._mcp_checking:
            return  # user navigated away while the check was in flight
        self._mcp_checking = False
        self._status = ""
        await self.app.push_screen_wait(
            _MCPTestResultModal(escape(f"Successfully connected to server: {address}"))
        )
        self._upsert_mcp_server(server)
        self._reset_mcp_transient_state()
        await self._render_mcp_list()

    async def _render_confirm(self) -> None:
        self._mode = "confirm"
        self._breadcrumb_text()
        await self._clear_body()
        body = self.query_one("#config-body", Vertical)
        options = [
            Option(
                Text.from_markup(f"[bold {theme['success']}]{_SAVE}[/bold {theme['success']}]"),
                id=_SAVE,
            ),
            Option(
                Text.from_markup(
                    f"[{theme['text_secondary']}]{_DISCARD}[/{theme['text_secondary']}]"
                ),
                id=_DISCARD,
            ),
            Option(_KEEP_EDITING, id=_KEEP_EDITING),
        ]
        option_list = _ConfigOptionList(*options)
        body.mount(option_list)
        option_list.focus()

    # ── Selection handling ────────────────────────────────────────────────

    @on(OptionList.OptionSelected)
    async def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        event.stop()
        option_id = event.option.id
        assert option_id is not None

        if self._mode == "confirm":
            if option_id == _KEEP_EDITING:
                await self._render_level()
                return
            if option_id == _SAVE:
                diff = diff_values(self._initial_values, self._staged)
                mcp_changes = (
                    list(self._mcp_servers)
                    if self._mcp_servers != self._initial_mcp_servers
                    else None
                )
                error = await self._on_apply(diff, mcp_changes)
                if error is not None:
                    await self._render_level(error)
                    return
            # Both Save (on success) and Discard close the whole panel.
            self.dismiss()
            return

        if self._mode == "mcp_list":
            self._cursor_by_path[(*self._path_key(), "mcp_list")] = (
                event.option_list.highlighted or 0
            )
            if option_id.startswith("server:"):
                self._mcp_server_index = int(option_id.split(":", 1)[1])
                await self._render_mcp_server()
            elif option_id == "mcp_load":
                await self._render_mcp_load_path()
            elif option_id == "mcp_manual":
                await self._render_mcp_manual_form()
            return

        if self._mode == "mcp_server":
            if option_id == "remove":
                del self._mcp_servers[self._mcp_server_index]
                await self._render_mcp_list()
                return
            server = self._mcp_servers[self._mcp_server_index]
            update: dict[str, object]
            if option_id == "audience":
                audiences = list(MCPAudience)
                following = (audiences.index(server.available_to) + 1) % len(audiences)
                update = {"available_to": audiences[following]}
            else:
                update = {"modes": server.modes ^ {AgentMode(option_id.split(":", 1)[1])}}
            self._mcp_servers[self._mcp_server_index] = server.model_copy(update=update)
            await self._render_mcp_server(event.option_list.highlighted or 0)
            return

        if self._mode == "mcp_load_select":
            self._mcp_select_cursor = event.option_list.highlighted or 0
            if option_id == "confirm_selection":
                for idx in sorted(self._mcp_selected):
                    self._upsert_mcp_server(self._mcp_candidates[idx])
                self._reset_mcp_transient_state()
                await self._render_mcp_list()
                return
            idx = int(option_id.split(":", 1)[1])
            self._mcp_selected.symmetric_difference_update({idx})
            await self._render_mcp_load_select()
            return

        node = self._path[-1]
        assert node.leaf is not None
        self._stage_value(node.leaf, option_id)
        self._path.pop()
        await self._render_level()

    @on(ListView.Selected)
    async def _on_row_selected(self, event: ListView.Selected) -> None:
        event.stop()
        if self._editor is not None:
            return
        row = event.item
        assert isinstance(row, _Row)
        self._cursor_by_path[self._path_key()] = event.list_view.index or 0
        leaf = row.node.leaf
        choices, reason = (
            leaf.options_and_reason(self._staged)
            if leaf is not None and leaf.kind == "choice"
            else ([], None)
        )
        if leaf is None or leaf.kind == "mcp_servers" or choices:
            self._path.append(row.node)
            await self._render_level()
        elif leaf.kind == "toggle":
            value = _step(leaf.options(self._staged), self._staged.get(leaf.field, ""), 1)
            self._stage_value(leaf, value)
            row.show(self._child_label(row.node))
        else:
            await self._start_edit(row, leaf)
            if reason is not None:
                self._error = f"{reason}, so type it in"
                self._breadcrumb_text()

    async def _start_edit(self, row: _Row, leaf: ConfigLeaf) -> None:
        """Edit *row*'s value in the row itself."""
        value = self._staged.get(leaf.field, "")
        self._editor = (
            _RowCycle(leaf.options(self._staged), value)
            if leaf.kind == "cycle"
            else _RowInput(value=value, placeholder=leaf.text_placeholder, password=leaf.secret)
        )
        self._edited_row = row
        row.show(escape(row.node.label))
        await row.mount(self._editor)
        self._editor.focus()
        self._breadcrumb_text()

    async def _end_edit(self, value: str | None) -> None:
        """Close the row's edit, staging *value* unless it is None."""
        row, editor = self._edited_row, self._editor
        assert row is not None and row.node.leaf is not None and editor is not None
        self._edited_row = self._editor = None
        if value is not None:
            self._stage_value(row.node.leaf, value)
        self._error = ""
        await editor.remove()
        row.show(self._child_label(row.node))
        self._breadcrumb_text()
        self.query_one(_ConfigList).focus()

    @on(_EditCancelled)
    async def _on_edit_cancelled(self, event: _EditCancelled) -> None:
        event.stop()
        if self._editor is not None:
            await self._end_edit(None)

    @on(_CycleSet)
    async def _on_cycle_set(self, event: _CycleSet) -> None:
        event.stop()
        await self._end_edit(event.value)

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        """Focus moving off an open edit, as by a click on another row, cancels it."""
        if self._editor is not None and event.widget is not self._editor:
            self.post_message(_EditCancelled())

    @on(_ToggleSelectAll)
    async def _on_toggle_select_all(self, event: _ToggleSelectAll) -> None:
        event.stop()
        if self._mode != "mcp_load_select":
            return
        if len(self._mcp_selected) == len(self._mcp_candidates):
            self._mcp_selected = set()
        else:
            self._mcp_selected = set(range(len(self._mcp_candidates)))
        await self._render_mcp_load_select()

    @on(Input.Submitted)
    async def _on_text_submitted(self, event: Input.Submitted) -> None:
        event.stop()
        value = event.value.strip()
        if self._mode == "mcp_load_path":
            await self._handle_mcp_load_path_submit(value)
            return
        if self._mode == "mcp_manual_form":
            # Enter in a text field advances to the next field rather than
            # submitting the whole form — only the trailing action row does.
            self._move_form_focus(1)
            return

        if event.input is not self._editor or self._edited_row is None:
            return
        leaf = self._edited_row.node.leaf
        assert leaf is not None
        if not value and not leaf.allow_empty:
            await self._end_edit(None)
            return
        if value and leaf.validate is not None:
            error = leaf.validate(value)
            if error is not None:
                self._error = error  # the edit stays open to fix the value
                self._breadcrumb_text()
                return
        await self._end_edit(value)

    def _stage_value(self, leaf: ConfigLeaf, value: str) -> None:
        stage(leaf, self._staged, value)

    @on(Input.Changed)
    async def _on_text_changed(self, event: Input.Changed) -> None:
        """Stage the manual-add MCP form's fields as they're typed."""
        if self._mode != "mcp_manual_form":
            return
        field_id = event.input.id or ""
        if field_id == "mcp-form-name":
            self._mcp_pending_name = event.value
        elif field_id == "mcp-form-address":
            self._mcp_pending_address = event.value
        elif field_id.startswith("mcp-form-header-name-"):
            await self._on_header_field_changed(
                int(field_id.removeprefix("mcp-form-header-name-")), 0, event.value
            )
        elif field_id.startswith("mcp-form-header-value-"):
            await self._on_header_field_changed(
                int(field_id.removeprefix("mcp-form-header-value-")), 1, event.value
            )

    async def _on_header_field_changed(self, row: int, col: int, value: str) -> None:
        """Update one header field, appending a fresh blank row once the
        current last row has both a name and a value filled in."""
        self._mcp_pending_headers[row][col] = value
        if row == len(self._mcp_pending_headers) - 1 and all(
            field.strip() for field in self._mcp_pending_headers[row]
        ):
            self._mcp_pending_headers.append(["", ""])
            # Only the new row: the user is typing in this one.
            new_row = self._mcp_header_row(row + 1)
            await self.query_one("#config-body", Vertical).mount(new_row, before="#mcp-form-action")

    # ── Navigation ─────────────────────────────────────────────────────────

    async def _go_back_one_level(self) -> bool:
        """Pop one level of the config tree. Returns False at the root."""
        if len(self._path) > 1:
            self._path.pop()
            await self._render_level()
            return True
        return False

    @on(_NavigateBack)
    async def _on_navigate_back(self, event: _NavigateBack) -> None:
        event.stop()
        if self._mode == "confirm":
            await self._render_level()
            return
        if self._mode in _MCP_WIZARD_MODES:
            self._reset_mcp_transient_state()
            await self._render_mcp_list()
            return
        await self._go_back_one_level()

    @on(_RequestClose)
    async def _on_request_close(self, event: _RequestClose) -> None:
        event.stop()
        if self._mode == "confirm":
            await self._render_level()  # Escape in the prompt keeps editing
            return
        if self._mode in _MCP_WIZARD_MODES:
            self._reset_mcp_transient_state()
            await self._render_mcp_list()
            return
        # Escape behaves like Left (step back one level) everywhere except
        # at the tree's root, where there's nothing left to step back to —
        # only there does it mean "leave the panel", prompting Save/Discard.
        if await self._go_back_one_level():
            return
        if diff_values(self._initial_values, self._staged) or (
            self._mcp_servers != self._initial_mcp_servers
        ):
            await self._render_confirm()
        else:
            self.dismiss()

    @on(_FormNavUp)
    def _on_form_nav_up(self, event: _FormNavUp) -> None:
        event.stop()
        self._move_form_focus(-1)

    @on(_FormNavDown)
    def _on_form_nav_down(self, event: _FormNavDown) -> None:
        event.stop()
        self._move_form_focus(1)

    @on(_McpTransportToggled)
    async def _on_mcp_transport_toggled(self, event: _McpTransportToggled) -> None:
        event.stop()
        self._mcp_pending_transport = event.transport
        await self._render_mcp_manual_form()  # its fields depend on the transport
