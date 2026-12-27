"""Component tests: DesktopIPythonSandbox running the real IPython kernel.

The sandbox wrapping is replaced by the bare command, so the kernel runs with
the host's interpreter; ``test_sandbox_desktop_real.py`` runs it in the real sandbox.
"""

import asyncio
import importlib.util
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from opendatasci.configs import OpenDataSciConfig
from opendatasci.sandbox import desktop as desktop_sandbox
from opendatasci.sandbox.base import StatefulExecResult
from opendatasci.sandbox.desktop import DesktopIPythonSandbox


@pytest.fixture
async def kernel(tmp_path: Path) -> AsyncIterator[DesktopIPythonSandbox]:
    sandbox = DesktopIPythonSandbox(
        workspace_path=tmp_path, timeout=20, operating_system=OpenDataSciConfig().operating_system
    )
    with (
        patch.object(sandbox._policy, "wrap", AsyncMock(side_effect=lambda command, **_: command)),
        patch.object(sandbox._policy, "prepare", AsyncMock()),
    ):
        yield sandbox
        await sandbox.close()


def _result(result: StatefulExecResult) -> str:
    """The ``text/plain`` of the cell's execute_result."""
    [value] = [o for o in result.outputs if o["output_type"] == "execute_result"]
    return value["data"]["text/plain"]


def _error(result: StatefulExecResult) -> dict[str, Any]:
    [error] = [o for o in result.outputs if o["output_type"] == "error"]
    return error


class TestOutputs:
    async def test_variables_persist_from_one_cell_to_the_next(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        assert await kernel.execute_python("x = 41") == StatefulExecResult(
            execution_count=1, outputs=[]
        )
        assert await kernel.execute_python("x + 1") == StatefulExecResult(
            execution_count=2,
            outputs=[
                {
                    "output_type": "execute_result",
                    "execution_count": 2,
                    "data": {"text/plain": "42"},
                    "metadata": {},
                }
            ],
        )

    async def test_printed_text_becomes_stream_outputs_in_order(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        outputs = (
            await kernel.execute_python(
                "import sys\n"
                "print('a')\n"
                "print('b')\n"
                "print('oops', file=sys.stderr)\n"
                "from IPython.display import display, HTML\n"
                "display(HTML('<b>x</b>'))\n"
                "print('c')"
            )
        ).outputs
        assert outputs == [
            {"output_type": "stream", "name": "stdout", "text": "a\nb\n"},
            {"output_type": "stream", "name": "stderr", "text": "oops\n"},
            {
                "output_type": "display_data",
                "data": {
                    "text/plain": "<IPython.core.display.HTML object>",
                    "text/html": "<b>x</b>",
                },
                "metadata": {},
            },
            {"output_type": "stream", "name": "stdout", "text": "c\n"},
        ]

    async def test_errors_carry_their_name_value_and_plain_traceback(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        error = _error(await kernel.execute_python("1 / 0"))
        assert (error["ename"], error["evalue"]) == ("ZeroDivisionError", "division by zero")
        assert error["traceback"]
        assert not any(re.search(r"\x1b\[", line) for line in error["traceback"])

    @pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="no matplotlib")
    async def test_figures_are_shown_as_png(self, kernel: DesktopIPythonSandbox) -> None:
        outputs = (
            await kernel.execute_python(
                "import matplotlib.pyplot as plt\nplt.plot([1, 2, 3])\nplt.show()"
            )
        ).outputs
        assert any("image/png" in o.get("data", {}) for o in outputs)


class TestEnvironment:
    async def test_runs_in_the_workspace_and_imports_its_modules(
        self, kernel: DesktopIPythonSandbox, tmp_path: Path
    ) -> None:
        (tmp_path / "helper.py").write_text("ANSWER = 42\n")
        assert _result(await kernel.execute_python("import os; os.getcwd()")) == repr(str(tmp_path))
        assert _result(await kernel.execute_python("import helper; helper.ANSWER")) == "42"

    async def test_secrets_in_the_host_environment_are_not_visible(
        self, kernel: DesktopIPythonSandbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        result = await kernel.execute_python("import os; os.environ.get('OPENAI_API_KEY')")
        assert result.outputs == []  # None has no execute_result

    async def test_the_kernel_is_wrapped_in_the_sandbox_policy(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        await kernel.execute_python("1")
        kernel._policy.wrap.assert_awaited_once()  # type: ignore[attr-defined]


class TestLifecycle:
    async def test_a_cell_past_the_timeout_is_interrupted_and_state_is_kept(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        kernel._timeout = 1
        await kernel.execute_python("y = 5")
        result = await kernel.execute_python("import time; time.sleep(30)")
        assert result.execution_count == 2
        interrupted, timed_out = [o for o in result.outputs if o["output_type"] == "error"]
        assert interrupted["ename"] == "KeyboardInterrupt"  # shows where the cell stopped
        assert timed_out["ename"] == "TimeoutError"
        assert "interrupted" in timed_out["evalue"]
        assert _result(await kernel.execute_python("y")) == "5"

    async def test_a_kernel_ignoring_the_interrupt_is_restarted(
        self, kernel: DesktopIPythonSandbox, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(desktop_sandbox, "_INTERRUPT_GRACE_SECONDS", 1)
        kernel._timeout = 1
        await kernel.execute_python("y = 5")
        error = _error(
            await kernel.execute_python(
                "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(30)"
            )
        )
        assert error["ename"] == "TimeoutError"
        assert "restarted" in error["evalue"]
        assert _error(await kernel.execute_python("y"))["ename"] == "NameError"

    async def test_a_dead_kernel_is_reported_and_the_next_cell_starts_a_new_one(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        await kernel.execute_python("y = 5")
        error = _error(await kernel.execute_python("import os; os._exit(1)"))
        assert error["ename"] == "KernelDied"
        assert (await kernel.execute_python("1")).execution_count == 1  # a new kernel
        assert _result(await kernel.execute_python("1 + 1")) == "2"

    async def test_restart_starts_over_with_an_empty_namespace(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        await kernel.execute_python("y = 5")
        await kernel.restart()
        assert _error(await kernel.execute_python("y"))["ename"] == "NameError"

    async def test_cancelling_a_cell_interrupts_it_and_keeps_the_kernel(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        await kernel.execute_python("y = 5")
        running = asyncio.create_task(kernel.execute_python("import time; time.sleep(30)"))
        await asyncio.sleep(1)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert _result(await asyncio.wait_for(kernel.execute_python("y"), 10)) == "5"

    async def test_interrupt_stops_the_running_cell_and_keeps_the_kernel(
        self, kernel: DesktopIPythonSandbox
    ) -> None:
        assert not await kernel.interrupt()  # nothing running
        await kernel.execute_python("y = 5")
        running = asyncio.create_task(
            kernel.execute_python("import time\nprint('started')\ntime.sleep(30)")
        )
        await asyncio.sleep(1)
        assert await kernel.interrupt()
        result = await asyncio.wait_for(running, 10)
        assert result.outputs[0]["text"] == "started\n"
        assert _error(result)["ename"] == "KeyboardInterrupt"
        assert _result(await kernel.execute_python("y")) == "5"
