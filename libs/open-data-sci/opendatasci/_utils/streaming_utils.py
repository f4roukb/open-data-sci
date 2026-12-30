_CONNECTION_EXC_NAMES = frozenset(
    ["ConnectError", "APIConnectionError", "ConnectionError", "NetworkError"]
)
_CONNECTION_KEYWORDS = frozenset(
    ["connection error", "connection refused", "name or service not known"]
)
_BUSY_STATUS_CODES = frozenset([429, 503, 529])
_BUSY_KEYWORDS = frozenset(["overloaded", "rate limit", "rate_limit", "too many requests"])


def format_stream_error(exc: Exception, server_url: str | None = None) -> str:
    """Return a user-friendly error message for a streaming exception.

    *server_url* is the user's own model server, if that is what the model runs on.
    """
    exc_type = type(exc).__name__
    msg = str(exc)
    msg_lower = msg.lower()
    if exc_type in _CONNECTION_EXC_NAMES or any(kw in msg_lower for kw in _CONNECTION_KEYWORDS):
        if server_url is not None:
            return (
                f"Connection error — could not reach your model server at {server_url}. "
                "Check that it is running and that this is its URL."
            )
        return (
            "Connection error — could not reach the API. "
            "Check your internet connection and verify your API key is valid."
        )
    if exc_type in ("AuthenticationError", "AuthError") or any(
        kw in msg_lower for kw in ("authentication", "api_key", "invalid x-api-key", "unauthorized")
    ):
        return f"Authentication error — your API key may be invalid or expired. ({msg})"
    if getattr(exc, "status_code", None) in _BUSY_STATUS_CODES or any(
        kw in msg_lower for kw in _BUSY_KEYWORDS
    ):
        return (
            "The model's provider is overloaded or is limiting your requests. "
            f"Wait a moment, then send a message to carry on. ({msg})"
        )
    return msg
