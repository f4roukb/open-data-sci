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
from opendatasci.models._rejections import is_context_overflow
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

    When a turn's intermediate steps take too much of the model's context, the
    compactor summarises them before the next LLM call.  Only the prompt
    presented to the model is affected; the stored graph state is unchanged, so
    the compactor remembers the summary for the turn's next calls.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm
        self._structured_llm = bind_structured_output(llm, _CompactedAgentLoop)
        self._system_prompt = MIDTURN_COMPACTOR_SYSTEM_PROMPT
        # The start of the turn that was compacted, its summary, and what replaces it.
        self._compacted: list[BaseMessage] = []
        self._summary = ""
        self._replacement: list[BaseMessage] = []

    def estimate_tokens(self, messages: list[BaseMessage]) -> int:
        """Return an approximate token count for *messages*."""
        return count_tokens_approximately(messages)

    def apply(self, turn: list[BaseMessage]) -> list[BaseMessage]:
        """*turn* with the steps compacted so far replaced by their summary."""
        done = len(self._compacted)
        if not done or turn[:done] != self._compacted:
            return turn
        return [*self._replacement, *turn[done:]]

    async def compact(self, turn: list[BaseMessage]) -> list[BaseMessage]:
        """Compact *turn* by summarising intermediate steps and return the reduced message list.

        The user's messages and the most recent agent step are always preserved;
        only the intermediate steps between them are replaced by a summary. The
        skill the agent loaded in those steps, and its file, follow the user
        message, so the agent keeps following them.

        Returns *turn* as :meth:`apply` does if it is not an ongoing turn, if there
        are no further steps to compact, or if the LLM call fails.
        """
        if not is_ongoing_turn(turn):
            return turn

        # Find the last AIMessage in the turn.
        last_ai_idx = next(
            (i for i in range(len(turn) - 1, -1, -1) if isinstance(turn[i], AIMessage)), 0
        )
        known = self.apply(turn) is not turn
        new_steps = turn[len(self._compacted) if known else 1 : last_ai_idx]
        if not new_steps:
            return self.apply(turn)

        try:
            summary = await self._summarize(new_steps, self._summary if known else "")
        except Exception:
            logger.exception("AgentLoopCompactor LLM call failed; the turn is not compacted")
            return self.apply(turn)

        intermediate = turn[1:last_ai_idx]
        self._compacted = turn[:last_ai_idx]
        self._summary = summary
        self._replacement = [
            turn[0],
            *(m for m in intermediate if is_user_message(m)),
            *_loaded_skill(intermediate),
            _CompactedAgentLoop(content=summary).to_message(),
        ]
        return self.apply(turn)

    async def _summarize(self, steps: list[BaseMessage], earlier: str) -> str:
        """The summary of *steps*, carrying on from the *earlier* one. Steps that
        are themselves too long for the model are summarised in parts."""
        text = render_turn(steps)
        if earlier:
            text = f"[SUMMARY OF THE STEPS BEFORE]\n{earlier}\n\n{text}"
        try:
            result: _CompactedAgentLoop = await self._structured_llm.ainvoke(
                [SystemMessage(content=self._system_prompt), HumanMessage(content=text)]
            )
        except Exception as exc:
            if len(steps) == 1 or not is_context_overflow(exc):
                raise
            half = len(steps) // 2
            return await self._summarize(steps[half:], await self._summarize(steps[:half], earlier))
        return result.content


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
