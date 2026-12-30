"""The long-lived IPython interpreter behind ``DesktopIPythonSandbox``.

Runs inside the sandbox with the agent's Python environment, as
``python -I -u _ipython_kernel.py``. It speaks JSON lines over stdin/stdout,
which pass through the sandbox where Jupyter's ZMQ sockets can't:

* in:  ``{"id": 1, "code": "..."}`` runs a cell; ``{"interrupt": true}``
  raises ``KeyboardInterrupt`` in the running cell, as Jupyter's interrupt does.
* out: ``{"id": 1, "execution_count": 1, "outputs": [...]}``, the cell's
  execution count and nbformat v4 outputs.

Cells run on the main thread; a reader thread takes requests, so an interrupt
can arrive while a cell runs. Output written straight to file descriptor 1
(C extensions, child processes) goes to stderr, never into the replies, and
cells find file descriptor 0 empty rather than reading the requests.
"""

import importlib.util
import json
import os
import queue
import signal
import sys
import threading
from typing import Any

from IPython.core.displayhook import DisplayHook
from IPython.core.displaypub import DisplayPublisher
from IPython.core.interactiveshell import InteractiveShell

# The running cell's outputs; the display classes below append to it.
_outputs: list[dict[str, Any]] = []


def _append_stream(name: str, text: str) -> None:
    last = _outputs[-1] if _outputs else None
    if last is not None and last["output_type"] == "stream" and last["name"] == name:
        last["text"] += text
    else:
        _outputs.append({"output_type": "stream", "name": name, "text": text})


def _interrupt_main_thread() -> None:
    if sys.platform == "win32":
        signal.raise_signal(signal.SIGINT)  # its handler runs on the main thread
    elif (main_thread := threading.main_thread().ident) is not None:
        signal.pthread_kill(main_thread, signal.SIGINT)


class _Stream:
    """``sys.stdout`` / ``sys.stderr`` while a cell runs."""

    def __init__(self, name: str) -> None:
        self.name = name

    def write(self, text: str) -> int:
        if text:
            _append_stream(self.name, text)
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


class _DisplayPublisher(DisplayPublisher):
    """``display()`` calls, inline figures included, become ``display_data`` outputs."""

    def publish(
        self,
        data: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        _outputs.append({"output_type": "display_data", "data": data, "metadata": metadata or {}})

    def clear_output(self, wait: bool = False) -> None:
        _outputs.clear()


class _DisplayHook(DisplayHook):
    """The value of a cell's last expression becomes its ``execute_result``."""

    def start_displayhook(self) -> None:
        pass

    def write_output_prompt(self) -> None:
        pass

    def write_format_data(
        self, format_dict: dict[str, Any], md_dict: dict[str, Any] | None = None
    ) -> None:
        _outputs.append(
            {
                "output_type": "execute_result",
                "execution_count": self.prompt_count,
                "data": format_dict,
                "metadata": md_dict or {},
            }
        )

    def finish_displayhook(self) -> None:
        pass


class _Shell(InteractiveShell):
    def enable_gui(self, gui: str | None = None) -> None:
        """Figures are shown inline, as ``display_data``: no GUI event loop to run."""

    def _showtraceback(self, etype: Any, evalue: Any, stb: list[str]) -> None:
        _outputs.append(
            {
                "output_type": "error",
                "ename": getattr(etype, "__name__", str(etype)),
                "evalue": str(evalue),
                "traceback": stb,
            }
        )


def main() -> None:
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    # Besides keeping cells off the requests: on Windows, loading some libraries
    # (NumPy among them) hangs while another thread waits on file descriptor 0.
    incoming = os.fdopen(os.dup(0), encoding="utf-8")
    empty = os.open(os.devnull, os.O_RDONLY)
    os.dup2(empty, 0)
    os.close(empty)
    sys.path.insert(0, "")  # like Jupyter: the workspace's own modules are importable

    shell = _Shell.instance(
        displayhook_class=_DisplayHook, display_pub_class=_DisplayPublisher, colors="nocolor"
    )
    if importlib.util.find_spec("matplotlib") is not None:
        shell.enable_matplotlib("inline")  # type: ignore[no-untyped-call]

    requests: queue.Queue[dict[str, Any] | None] = queue.Queue()
    running = threading.Lock()

    def read_requests() -> None:
        for line in incoming:
            request = json.loads(line)
            if request.get("interrupt"):
                if running.locked():
                    _interrupt_main_thread()
            else:
                requests.put(request)
        requests.put(None)  # stdin closed: the host is done with this kernel

    threading.Thread(target=read_requests, daemon=True).start()

    while (request := requests.get()) is not None:
        _outputs.clear()
        sys.stdout, sys.stderr = _Stream("stdout"), _Stream("stderr")
        try:
            with running:
                shell.run_cell(request["code"], store_history=True)  # type: ignore[no-untyped-call]
        except KeyboardInterrupt:  # an interrupt landing just outside the cell
            pass
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        count = shell.execution_count - 1  # run_cell has moved on to the next one
        replies.write(
            json.dumps({"id": request["id"], "execution_count": count, "outputs": _outputs}) + "\n"
        )
        replies.flush()


if __name__ == "__main__":
    main()
