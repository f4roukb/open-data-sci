"""Unit tests for opendatasci.sandbox._ipython_kernel.

The kernel is a standalone script run as a subprocess; tests send it JSON-line
requests on stdin and read its replies from stdout. Its behaviour inside
``DesktopIPythonSandbox`` is covered by tests/component/test_sandbox_desktop_ipython.py.
"""

import json
import subprocess
import sys

from opendatasci.sandbox.desktop import _KERNEL_SCRIPT


def _run(*cells: str) -> list[dict]:
    """Run *cells* in one kernel and return its replies."""
    requests = "".join(json.dumps({"id": i, "code": c}) + "\n" for i, c in enumerate(cells, 1))
    result = subprocess.run(
        [sys.executable, "-I", "-u", str(_KERNEL_SCRIPT)],
        input=requests,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return [json.loads(line) for line in result.stdout.splitlines()]


def test_replies_carry_the_request_id_and_execution_count() -> None:
    assert _run("x = 1", "x + 1") == [
        {"id": 1, "execution_count": 1, "outputs": []},
        {
            "id": 2,
            "execution_count": 2,
            "outputs": [
                {
                    "output_type": "execute_result",
                    "execution_count": 2,
                    "data": {"text/plain": "2"},
                    "metadata": {},
                }
            ],
        },
    ]


def test_output_written_straight_to_fd_1_stays_out_of_the_replies() -> None:
    [reply] = _run("import os; os.write(1, b'raw\\n'); print('ok')")
    assert reply["outputs"] == [{"output_type": "stream", "name": "stdout", "text": "ok\n"}]
