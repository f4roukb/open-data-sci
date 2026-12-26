"""AgentLoopCompactor: LLM-based in-turn context compaction for ReAct loops."""

import logging
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from pydantic import BaseModel

from opendatasci.memory.messages import (
    SkillMessage,
    TaskMessage,
    ToolOutputMessage,
    is_ongoing_turn,
    is_user_message,
    render_turn,
)
from opendatasci.models.factory import bind_structured_output
from opendatasci.prompts.prompt_templates import MIDTURN_COMPACTOR_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


class _CompactedAgentLoop(BaseModel):
    content: str

    def to_message(self) -> SystemMessage:
        """Return the compacted steps as a SystemMessage for injection into the turn."""
        return SystemMessage(
            content=f"<compacted_agent_loop>\n{self.content}\n</compacted_agent_loop>"
        )


class AgentLoopCompactor:
    """Reduces an in-progress agent turn to fit within the token budget.

    When a turn's intermediate steps exceed the configured threshold, the
    compactor summarises them before the next LLM call.  Only the prompt
    presented to the model is affected; the stored graph state is unchanged.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm
        self._structured_llm = bind_structured_output(llm, _CompactedAgentLoop)
        self._system_prompt = MIDTURN_COMPACTOR_SYSTEM_PROMPT

    def estimate_tokens(self, messages: list[BaseMessage]) -> int:
        """Return an approximate token count for *messages*."""
        return count_tokens_approximately(messages)

    async def compact(self, turn: list[BaseMessage]) -> list[BaseMessage]:
        """Compact *turn* by summarising intermediate steps and return the reduced message list.

        The user's messages and the most recent agent step are always preserved;
        only the intermediate steps between them are replaced by a summary. The
        skill the agent loaded in those steps, and its file, follow the user
        message, so the agent keeps following them.

        Returns *turn* unchanged if it is not an ongoing turn, if there are no
        intermediate steps to compact, or if the LLM call fails.
        """
        if not is_ongoing_turn(turn):
            return turn

        # Find the last AIMessage in the turn.
        last_ai_idx = -1
        for i in range(len(turn) - 1, -1, -1):
            if isinstance(turn[i], AIMessage):
                last_ai_idx = i
                break

        if last_ai_idx == -1:
            return turn

        intermediate = turn[1:last_ai_idx]
        if not intermediate:
            return turn

        try:
            result: _CompactedAgentLoop = await self._structured_llm.ainvoke(
                [
                    SystemMessage(content=self._system_prompt),
                    HumanMessage(content=render_turn(intermediate)),
                ]
            )

            user_message: BaseMessage = turn[0]
            compaction_message: BaseMessage = result.to_message()
            later_user_messages = [m for m in intermediate if is_user_message(m)]
            rest_of_turn: list[BaseMessage] = turn[last_ai_idx:]
            return [
                user_message,
                *later_user_messages,
                *_loaded_skill(intermediate),
                compaction_message,
                *rest_of_turn,
            ]
        except Exception:
            logger.exception("AgentLoopCompactor LLM call failed; return uncompacted turn")
            return turn


def _loaded_skill(messages: list[BaseMessage]) -> list[SkillMessage]:
    """The last skill loaded in *messages*, then the last file loaded after it:
    loading a skill replaces the one before and its file."""
    loaded: list[SkillMessage] = []
    for message in messages:
        if isinstance(message, SkillMessage):
            if message.path is None:
                loaded = [message]
            elif loaded:
                loaded = [loaded[0], message]
    return loaded


class TurnRewinder:
    """Removes turns from a conversation history."""

    def rewind_last_turn(
        self,
        chat_history: list[BaseMessage],
        keep_user_message: bool = False,
    ) -> list[BaseMessage]:
        """Remove the last turn from *chat_history*.

        The last turn is rewound regardless of whether it has completed — an
        in-progress turn (started but no final agent response yet) is treated
        the same as a completed one.

        By default the message(s) that opened the turn are also dropped,
        **except** any :class:`~opendatasci.memory.messages.TaskMessage` —
        a background task's result is never the user's to discard, so it is
        always retained. Pass ``keep_user_message=True`` to additionally
        retain the non-task opener message(s) and drop only the agent
        response and any intermediate tool messages. A turn may open with
        more than one leading message; the whole run is treated as one
        opener.

        Args:
            chat_history: The full conversation message list.
            keep_user_message: When ``True``, the non-task messages that
                opened the last turn are also retained. Defaults to ``False``.

        Returns:
            A new list with the last turn removed, or a copy of
            *chat_history* unchanged if no turn start is found.
        """
        # Locate the last message of the opening run (the most recent
        # HumanMessage), then walk backward through the contiguous run of
        # HumanMessages to find where it begins. What a tool left for the model
        # (ToolOutputMessage, SkillMessage) comes mid-turn, so it never opens one.
        end_of_opener = -1
        for i in range(len(chat_history) - 1, -1, -1):
            if isinstance(chat_history[i], HumanMessage) and not isinstance(
                chat_history[i], ToolOutputMessage | SkillMessage
            ):
                end_of_opener = i
                break

        if end_of_opener == -1:
            return list(chat_history)

        start_idx = end_of_opener
        while start_idx > 0 and isinstance(chat_history[start_idx - 1], HumanMessage):
            start_idx -= 1

        opener = chat_history[start_idx : end_of_opener + 1]
        kept_opener = [msg for msg in opener if isinstance(msg, TaskMessage) or keep_user_message]
        return list(chat_history[:start_idx]) + kept_opener
