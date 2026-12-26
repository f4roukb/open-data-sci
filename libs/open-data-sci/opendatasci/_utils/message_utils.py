"""LangChain message utilities."""

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage


def to_text_content_blocks(text: str | list[str]) -> list[dict[str, Any]]:
    """Wrap plain text as a content-block list, one block per string."""
    texts = [text] if isinstance(text, str) else text
    return [{"type": "text", "text": t} for t in texts]


def get_message_text_content(msg: BaseMessage) -> str:
    """Extract plain text from a message, skipping non-text blocks (e.g. thinking)."""
    content = msg.content
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return str(content).strip()
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text" and (stripped := block.get("text", "").strip()):
                parts.append(stripped)
        elif isinstance(block, str):
            if stripped := block.strip():
                parts.append(stripped)
    return "\n".join(parts)


def prepend_messages(
    history: list[BaseMessage],
    messages: list[BaseMessage],
) -> list[BaseMessage]:
    """Prepend *messages* to *history*, dropping any existing SystemMessages from *history*."""
    non_system = [m for m in history if not isinstance(m, SystemMessage)]
    return messages + non_system


def is_ai_message_with_tool_calls(msg: BaseMessage) -> bool:
    return isinstance(msg, AIMessage) and bool(msg.tool_calls)


def is_final_ai_message(msg: BaseMessage) -> bool:
    """Return True if *msg* is an AIMessage with no pending tool calls."""
    return isinstance(msg, AIMessage) and not is_ai_message_with_tool_calls(msg)


def get_final_ai_message(chat_history: list[BaseMessage]) -> AIMessage:
    """Return the last AIMessage in *chat_history*, or raise ValueError if none exists."""
    for msg in reversed(chat_history):
        if isinstance(msg, AIMessage):
            return msg
    raise ValueError("No AIMessage found in chat history")


def get_thoughts(msg: AIMessage) -> str:
    """Return the concatenated thinking content from *msg*, or an empty string if none."""
    content = msg.content
    if isinstance(content, str):
        return ""
    return "\n".join(
        block.get("thinking", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "thinking"
    )
