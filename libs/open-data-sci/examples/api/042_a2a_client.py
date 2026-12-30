"""042 — Call an OpenDataSci A2A service (040/041) over plain HTTP.

Sends one message as a tenant and prints the agent's
response. Any A2A client works; this one uses only httpx to show the wire
format. A follow-up message with the same CONTEXT_ID continues the conversation.

Prerequisites:
    pip install httpx
    uvicorn 040_fastapi_a2a_local:app --port 8080   # in another terminal

Usage:
    python 042_a2a_client.py "What can you do with a CSV file?"
"""

import sys
import uuid

import httpx

URL = "http://localhost:8080/a2a"
TENANT = "acme"  # picks the tenant's workspace and stores
CONTEXT_ID = "demo-conversation"  # becomes the agent's session


def send(text: str) -> dict:
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "SendMessage",
        "params": {
            "tenant": TENANT,
            "message": {
                "messageId": uuid.uuid4().hex,
                "role": "ROLE_USER",
                "contextId": CONTEXT_ID,
                "parts": [{"text": text}],
            },
        },
    }
    response = httpx.post(
        URL,
        json=request,
        headers={"A2A-Version": "1.0"},
        timeout=600,  # a turn can run for minutes
    )
    response.raise_for_status()
    body = response.json()
    if "error" in body:
        raise RuntimeError(body["error"])
    return body["result"]["task"]


if __name__ == "__main__":
    task = send(" ".join(sys.argv[1:]) or "What can you do?")
    state = task["status"]["state"]
    print(f"[{state}]")
    if state == "TASK_STATE_INPUT_REQUIRED":
        # The agent asked a question or needs approval: reply on the same task with
        # "taskId": task["id"] in the message ("yes"/"no" answers an approval).
        print(task["status"]["message"]["parts"][0]["text"])
    for artifact in task.get("artifacts", []):
        print(artifact["parts"][0]["text"])
