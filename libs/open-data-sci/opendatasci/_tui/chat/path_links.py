"""Paths in the agent's messages become links that reveal them in the file manager.

``path_link_parser`` adds a markdown-it rule that turns a path into a ``file:``
link, but only when the path exists: relative to the workspace, absolute, or
under ``~``. Text in backticks is linked whenever it names a path. A word in
prose also needs a ``/`` or a file extension, so "the data" stays plain text
even when the workspace has a ``data/`` folder.

Textual's Markdown hands clicked links to ``App.open_url``, which reveals
``file:`` links with ``reveal_in_file_manager``.
"""

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.token import Token

from opendatasci.entities.operating_systems import OperatingSystem

# A path in prose has a separator or a file extension. Segments don't end in
# a dot, so a sentence's full stop isn't taken as part of the path.
_SEGMENT = r"(?:\.\.?|\.?[\w\-]+(?:\.[\w\-]+)*)"
_SEP = r"[/\\]"
_PROSE_PATH = re.compile(
    rf"(?:~|[A-Za-z]:)?{_SEP}?{_SEGMENT}(?:{_SEP}{_SEGMENT})+{_SEP}?"
    r"|\b[\w\-]+(?:\.[\w\-]+)*\.[A-Za-z]\w{0,7}\b"
)


def _existing_path(text: str, root: Path) -> Path | None:
    """The existing path *text* names, relative to *root* unless absolute."""
    if not text.strip() or "\n" in text or "://" in text:
        return None
    try:
        path = Path(text).expanduser()
        path = path if path.is_absolute() else root / path
        return path.resolve() if path.exists() else None
    except (OSError, ValueError):
        return None


def _link(path: Path, inner: list[Token]) -> list[Token]:
    return [
        Token("link_open", "a", 1, attrs={"href": path.as_uri()}),
        *inner,
        Token("link_close", "a", -1),
    ]


def _text(content: str) -> Token:
    return Token("text", "", 0, content=content)


def _link_prose(token: Token, root: Path) -> list[Token]:
    """*token* split so the paths in its text are links."""
    out: list[Token] = []
    rest = 0
    for match in _PROSE_PATH.finditer(token.content):
        path = _existing_path(match.group(), root)
        if path is None:
            continue
        if match.start() > rest:
            out.append(_text(token.content[rest : match.start()]))
        out.extend(_link(path, [_text(match.group())]))
        rest = match.end()
    if not out:
        return [token]
    if rest < len(token.content):
        out.append(_text(token.content[rest:]))
    return out


def _link_paths(state: StateCore, root: Path) -> None:
    for block in state.tokens:
        if block.type != "inline" or not block.children:
            continue
        children: list[Token] = []
        in_link = 0
        for token in block.children:
            in_link += token.type == "link_open"
            in_link -= token.type == "link_close"
            if in_link or token.type == "link_close":
                children.append(token)
            elif token.type == "code_inline" and (path := _existing_path(token.content, root)):
                children.extend(_link(path, [token]))
            elif token.type == "text":
                children.extend(_link_prose(token, root))
            else:
                children.append(token)
        block.children = children


def path_link_parser(root: Path) -> Callable[[], MarkdownIt]:
    """A Markdown parser factory that links the paths under *root*."""

    def factory() -> MarkdownIt:
        parser = MarkdownIt("gfm-like")
        # Before linkify, which would make "report.md" a link to http://report.md.
        parser.core.ruler.before("linkify", "path_links", lambda state: _link_paths(state, root))
        return parser

    return factory


def reveal_in_file_manager(path: Path, operating_system: OperatingSystem | None) -> None:
    """Show *path* in the file manager: a folder opened, a file selected in its folder.

    Raises:
        OSError: When no file manager could be started.
    """
    if operating_system is OperatingSystem.MACOS:
        # ``open`` on a folder would launch it if it's an app bundle; ask for Finder.
        argv = ["open", "-a", "Finder", str(path)] if path.is_dir() else ["open", "-R", str(path)]
    elif operating_system is OperatingSystem.WINDOWS:
        argv = ["explorer", str(path)] if path.is_dir() else ["explorer", f"/select,{path}"]
    elif path.is_dir():
        argv = ["xdg-open", str(path)]
    elif _select_with_freedesktop(path):
        return
    else:
        argv = ["xdg-open", str(path.parent)]
    subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _select_with_freedesktop(path: Path) -> bool:
    """Ask the file manager to select *path* (freedesktop ``FileManager1``); True if it did."""
    try:
        result = subprocess.run(
            [
                "dbus-send",
                "--session",
                "--print-reply",
                "--dest=org.freedesktop.FileManager1",
                "--type=method_call",
                "/org/freedesktop/FileManager1",
                "org.freedesktop.FileManager1.ShowItems",
                f"array:string:{path.as_uri()}",
                "string:",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0
