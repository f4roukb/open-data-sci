"""Component tests: the port forwarder script (``opendatasci/sandbox/_port_forwarder.py``).

In production the host listens on ``127.0.0.1:<port>`` and passes the socket to
the script, run inside the sandbox, which relays each connection to the server
on the same port there. Here the real script runs as a subprocess with real
sockets but no sandbox: the "server inside" listens on another port of this
machine's localhost, which the script is told to relay to.
"""

import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

import opendatasci.sandbox as _sandbox_pkg

FORWARDER = Path(_sandbox_pkg.__file__).parent / "_port_forwarder.py"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="passes a socket fd")


def _listen() -> socket.socket:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    return listener


def _upper_echo(listener: socket.socket) -> None:
    """A server that answers each connection with what it read, upper-cased, once
    the client has finished sending."""
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            data = b""
            while chunk := conn.recv(65536):
                data += chunk
            conn.sendall(data.upper())


def _exchange(port: int, payload: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as client:
        client.sendall(payload)
        client.shutdown(socket.SHUT_WR)
        reply = b""
        while chunk := client.recv(65536):
            reply += chunk
        return reply


def _start_forwarder(host: socket.socket, server_port: int) -> subprocess.Popen[bytes]:
    host.set_inheritable(True)
    fd = host.fileno()
    return subprocess.Popen(
        [sys.executable, "-I", str(FORWARDER), str(fd), str(server_port)],
        pass_fds=(fd,),
        stdin=subprocess.DEVNULL,
    )


@pytest.fixture
def server() -> Iterator[int]:
    listener = _listen()
    threading.Thread(target=_upper_echo, args=(listener,), daemon=True).start()
    yield listener.getsockname()[1]
    listener.close()


@pytest.fixture
def forwarded(server: int) -> Iterator[int]:
    """The host port, relayed to *server* by the real script."""
    host = _listen()
    proc = _start_forwarder(host, server)
    yield host.getsockname()[1]
    proc.kill()
    proc.wait()
    host.close()


def test_a_connection_is_relayed_both_ways(forwarded: int) -> None:
    assert _exchange(forwarded, b"hello") == b"HELLO"


def test_large_payloads_arrive_whole(forwarded: int) -> None:
    payload = bytes(range(97, 123)) * 200_000  # ~5 MB
    assert _exchange(forwarded, payload) == payload.upper()


def test_concurrent_connections_are_each_relayed(forwarded: int) -> None:
    replies: dict[int, bytes] = {}

    def talk(i: int) -> None:
        replies[i] = _exchange(forwarded, f"client {i}".encode())

    threads = [threading.Thread(target=talk, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert replies == {i: f"CLIENT {i}".encode() for i in range(8)}


def test_before_the_server_is_up_a_client_is_closed_and_the_relay_keeps_going() -> None:
    probe = _listen()
    server_port = probe.getsockname()[1]
    probe.close()  # nothing listens there yet
    host = _listen()
    proc = _start_forwarder(host, server_port)
    try:
        try:  # closed: unread data makes the close a reset
            assert _exchange(host.getsockname()[1], b"early") == b""
        except ConnectionResetError:
            pass
        late = socket.socket()
        late.bind(("127.0.0.1", server_port))
        late.listen()
        threading.Thread(target=_upper_echo, args=(late,), daemon=True).start()
        assert _exchange(host.getsockname()[1], b"late") == b"LATE"
        late.close()
    finally:
        proc.kill()
        proc.wait()
        host.close()


def test_the_relay_exits_with_its_parent(server: int, tmp_path: Path) -> None:
    host = _listen()
    host.set_inheritable(True)
    fd = host.fileno()
    pid_file = tmp_path / "pid"
    # A shell starts the relay in the background, as the sandboxed command does,
    # and ends at once: the relay must not outlive it.
    command = f"{sys.executable} -I {FORWARDER} {fd} {server} & echo $! > {pid_file}; sleep 0.5"
    subprocess.run(command, shell=True, pass_fds=(fd,), check=True)
    host.close()
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    pytest.fail("the relay outlived its parent")
