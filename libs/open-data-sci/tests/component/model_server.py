"""A scripted model server that speaks the OpenAI API over HTTP, as llama.cpp and vLLM do."""

import http.server
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from opendatasci.configs import OpenDataSciConfig

MODEL = "main-model"
SECONDARY_MODEL = "small-model"

Request = dict[str, Any]

# Fits both a turn's summary and that of the steps of a long turn.
_SUMMARY = json.dumps({"content": "The earlier steps, in short.", "step_batches": []})


def calls(*tool_calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """A reply that calls tools, each given as its name and arguments."""
    return {
        "content": "",
        "tool_calls": [
            {
                "index": i,
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"summary": "Working", **arguments}),
                },
            }
            for i, (name, arguments) in enumerate(tool_calls)
        ],
    }


class ModelServer:
    """Answers the agent's model with the *replies* given to :meth:`will_reply`, in order.

    *refuse* may turn a request down, with a status and an error message. Requests
    for a summary, which come without tools, get :data:`_SUMMARY`.
    """

    def __init__(self) -> None:
        self.url = ""
        self.refuse: Callable[[Request], tuple[int, str] | None] = lambda _request: None
        self.accepted: list[Request] = []
        self.refused: list[Request] = []
        self.received = ""  # everything both models were ever sent
        self.vulnerabilities: list[dict[str, Any]] = []
        self._replies: list[str | dict[str, Any]] = []

    def will_reply(self, *replies: str | dict[str, Any]) -> None:
        self._replies += replies

    def config(self, **settings: Any) -> OpenDataSciConfig:
        """The configuration of an agent whose models are this server's."""
        return OpenDataSciConfig(
            provider="openai_compatible_server",
            model=MODEL,
            secondary_model=SECONDARY_MODEL,
            llm_server_base_url=f"{self.url}/v1",
            **settings,
        )

    @property
    def last_request(self) -> Request:
        return self.accepted[-1]

    def answer(self, raw: str) -> tuple[int, dict[str, Any]]:
        """The status, and the message or the error."""
        self.received += raw
        request = json.loads(raw)
        if refusal := self.refuse(request):
            self.refused.append(request)
            return refusal[0], {"error": {"message": refusal[1], "code": refusal[0]}}
        if not request.get("tools"):
            return 200, {"content": _SUMMARY}
        self.accepted.append(request)
        if not self._replies:
            return 400, {"error": {"message": "the test expected no more requests"}}
        reply = self._replies.pop(0)
        return 200, {"content": reply} if isinstance(reply, str) else reply


def tools_offered(request: Request) -> set[str]:
    return {tool["function"]["name"] for tool in request.get("tools", [])}


def tool_results(request: Request) -> list[str]:
    return [_text(m["content"]) for m in request["messages"] if m["role"] == "tool"]


def system_prompt(request: Request) -> str:
    return "\n".join(_text(m["content"]) for m in request["messages"] if m["role"] == "system")


def has_image(request: Request) -> bool:
    return any(
        block["type"] == "image_url"
        for message in request["messages"]
        if isinstance(message.get("content"), list)
        for block in message["content"]
    )


def _text(content: str | list[dict[str, Any]]) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content)


@contextmanager
def run_model_server() -> Iterator[ModelServer]:
    model = ModelServer()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"])).decode()
            if self.path == "/osv":  # the vulnerability database, for installations
                self._send(200, "application/json", json.dumps({"vulns": model.vulnerabilities}))
                return
            status, message = model.answer(raw)
            if status != 200:
                self._send(status, "application/json", json.dumps(message))
                return
            message = {"role": "assistant", **message}
            finish = "tool_calls" if message.get("tool_calls") else "stop"
            reply = {"id": "r", "created": 0, "model": MODEL}
            if json.loads(raw).get("stream"):
                parts = [
                    {**reply, "object": "chat.completion.chunk", "choices": [choice]}
                    for choice in (
                        {"index": 0, "delta": message, "finish_reason": None},
                        {"index": 0, "delta": {}, "finish_reason": finish},
                    )
                ]
                body = "".join(f"data: {json.dumps(part)}\n\n" for part in parts)
                self._send(200, "text/event-stream", body + "data: [DONE]\n\n")
            else:
                choice = {"index": 0, "message": message, "finish_reason": finish}
                body = json.dumps({**reply, "object": "chat.completion", "choices": [choice]})
                self._send(200, "application/json", body)

        def _send(self, status: int, content_type: str, body: str) -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    model.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield model
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
