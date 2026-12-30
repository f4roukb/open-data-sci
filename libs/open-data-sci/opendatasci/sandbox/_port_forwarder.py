"""Relays connections from a host socket to a server inside the sandbox.

On Linux the sandbox has a network of its own, so a server started there (e.g.
``streamlit run``) can't be reached from the host. The host opens a listening
socket on its own ``127.0.0.1:<port>`` and passes it in as an inherited file
descriptor; this script accepts each connection on it and relays it to the same
port inside the sandbox. Nothing else crosses: the sandbox's outgoing network is
unchanged.

Usage: ``python -I _port_forwarder.py FD PORT``. Copied into each sandbox's
session folder and run with the sandbox's interpreter, so it stays standalone:
standard library only, never the ``opendatasci`` package. It exits when its
parent (the shell running the server's command) does.
"""

import os
import socket
import sys
import threading
import time

_CHUNK = 64 * 1024


def _pipe(source: socket.socket, destination: socket.socket) -> None:
    """Copy *source* to *destination* until *source* ends, then end *destination*'s writes."""
    try:
        while data := source.recv(_CHUNK):
            destination.sendall(data)
    except OSError:
        pass
    try:
        destination.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def _relay(client: socket.socket, port: int) -> None:
    """Relay *client* to the server on *port* both ways, until both sides are done."""
    try:
        server = socket.create_connection(("localhost", port))
    except OSError:  # the server isn't up (yet): the client sees a closed connection
        client.close()
        return
    upstream = threading.Thread(target=_pipe, args=(client, server), daemon=True)
    upstream.start()
    _pipe(server, client)
    upstream.join()
    server.close()
    client.close()


def _exit_with_parent() -> None:
    parent = os.getppid()
    while os.getppid() == parent:
        time.sleep(1)
    os._exit(0)


def main(fd: int, port: int) -> None:
    listener = socket.socket(fileno=fd)
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    while True:
        client, _ = listener.accept()
        threading.Thread(target=_relay, args=(client, port), daemon=True).start()


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
