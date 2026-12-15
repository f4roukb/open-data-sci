"""Slash command registry and display-text formatters for the OpenDataSci TUI."""

from opendatasci.models.providers import Provider

SLASH_COMMANDS: list[str] = [
    "/cancel-all-messages",
    "/cancel-message",
    "/clear",
    "/compact",
    "/config",
    "/exit",
    "/help",
    "/ls-workspace",
    "/models",
    "/settings",
    "/when-done",
]

SLASH_COMMAND_DESCRIPTIONS: dict[str, str] = {
    "/cancel-all-messages": "Cancel all queued messages",
    "/cancel-message": "Cancel the most recently queued message",
    "/clear": "Clear conversation context",
    "/compact": "Summarize conversation history, keeping what you say",
    "/config": "Open the configuration panel (display, models, personalization, and more)",
    "/exit": "Exit OpenDataSci",
    "/help": "Show all commands",
    "/ls-workspace": "List workspace files",
    "/models": "Pick the primary and secondary provider and model",
    "/settings": "Same as /config",
    "/when-done": "Tell the agent what to do once it has answered",
}

# What a command takes after it, shown dimmed in the input until the user types it.
SLASH_COMMAND_ARGUMENT_HINTS: dict[str, str] = {
    "/compact": "what should I remember?",
    "/when-done": "what to do next?",
}

# Keyboard shortcuts that duplicate a slash command, keyed by that command.
# Sourced from OpenDataSciApp.BINDINGS in _tui/app.py — keep in sync.
SLASH_COMMAND_SHORTCUTS: dict[str, str] = {
    "/clear": "Ctrl+L",
}

_PROVIDER_DISPLAY: dict[Provider, str] = {
    Provider.ANTHROPIC: "Anthropic",
    Provider.OPENAI: "OpenAI",
    Provider.BEDROCK: "AWS Bedrock",
    Provider.GEMINI: "Google",
    Provider.VERTEXAI: "Google Vertex AI",
    Provider.AZURE: "Azure OpenAI",
    Provider.OLLAMA: "Ollama",
    Provider.OPENAI_COMPATIBLE_SERVER: "OpenAI-compatible server",
}


_COMMAND_HELP_TEXT: dict[str, str] = {
    "/cancel-all-messages": "Cancel all messages queued while the agent was busy",
    "/cancel-message": "Cancel the most recently queued message",
    "/clear": "Clear all conversation context",
    "/compact": (
        "Summarize and compress the conversation history; text after it says what to "
        "remember (e.g. `/compact keep the model scores`)"
    ),
    "/config": "Open the configuration panel (display, models, personalization, and more)",
    "/exit": "Exit OpenDataSci",
    "/help": "Show this help message",
    "/ls-workspace": "List files in the workspace",
    "/models": "Pick the primary and secondary provider and model",
    "/settings": "Same as /config",
    "/when-done": (
        "Send a message only once the agent has given its final answer, after anything "
        "else queued (e.g. `/when-done now write the report`)"
    ),
}

# Global keyboard shortcuts with no slash-command equivalent (see
# OpenDataSciApp.BINDINGS in _tui/app.py, kept in sync by hand).
_GENERAL_SHORTCUTS: list[tuple[str, str]] = [
    ("Ctrl+C", "Stop the running agent turn, or quit (press twice while idle)"),
    ("Ctrl+Q", "Quit"),
    ("Escape", "Focus the input box; cancel a pending choice or completion popup"),
    ("Tab", "Cycle @file and /command completions"),
]


def format_help_message() -> str:
    """Return the Markdown text shown by the /help command."""
    lines = ["## Available Commands\n"]
    for cmd in SLASH_COMMANDS:
        shortcut = SLASH_COMMAND_SHORTCUTS.get(cmd)
        suffix = f" (**{shortcut}**)" if shortcut else ""
        lines.append(f"- **{cmd}**{suffix} — {_COMMAND_HELP_TEXT[cmd]}")

    lines.append("\n## Keyboard Shortcuts\n")
    for key, desc in _GENERAL_SHORTCUTS:
        lines.append(f"- **{key}** — {desc}")

    lines.append("\n**Tip:** Type `/` to see commands via autocomplete, or `@` to attach a file.")
    return "\n".join(lines)


def format_missing_api_key_message(provider: str, key_field: str) -> str:
    """Return the Markdown text shown when switching to *provider* needs a missing API key."""
    try:
        provider_label = _PROVIDER_DISPLAY[Provider(provider)]
    except (KeyError, ValueError):
        provider_label = provider.title()
    env_var = key_field.upper()
    return (
        f"No API key configured for {provider_label}. "
        f"Set the {env_var} environment variable and try again."
    )
