"""Human-in-the-loop approval for potentially impactful agent actions.

``HumanApprovalManager`` pauses the agent graph before a guarded action runs,
shows the user an LLM-generated plain-language summary of what the agent wants
to execute (plus a heads-up when the action could harm their device or active
work), and resumes with the user's yes/no decision.
"""

import logging
from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel
from opendatasci.agents.interrupts import ApprovalRequest, ask_user
from opendatasci.models.factory import bind_structured_output

logger = logging.getLogger(__name__)

_FALLBACK_HEADS_UP = (
    "I tried to assess what this command could do to your device or your active "
    "work, but the check failed temporarily. If you are not sure the command is "
    "safe, play it safe and decline it."
)


class _CommandImpactAssessment(BaseModel):
    """Structured-output schema whose field descriptions prompt the LLM.

    Kept private so prompting stays dissociated from the public
    :class:`CommandImpactAssessment` business object and its documentation.
    """

    description: str = Field(
        description=(
            "One short paragraph, addressed directly to the user, explaining in plain "
            "language what the command will do on their machine and why the agent "
            "wants to run it. No markdown, no jargon."
        )
    )
    has_negative_impact: bool = Field(
        description=(
            "True when running the command could negatively affect the user's device "
            "or active work, in the short or long term (e.g. modifying or deleting "
            "files, consuming significant resources, changing system state, or "
            "leaking data). False for purely read-only, low-cost commands."
        )
    )
    heads_up: str = Field(
        description=(
            "Only when has_negative_impact is true: a concise warning describing the "
            "potential short-term and/or long-term negative impact on the user's "
            "device or active work. Empty string when has_negative_impact is false."
        )
    )


class CommandImpactAssessment(FrozenStrictBaseModel):
    """What a command does, explained to the user.

    Attributes:
        description: What it does, in plain language.
        heads_up: What could go wrong, or ``None``.
    """

    description: str
    heads_up: str | None

    @classmethod
    def from_structured(cls, raw: _CommandImpactAssessment) -> "CommandImpactAssessment":
        heads_up = raw.heads_up.strip() if raw.has_negative_impact else ""
        return cls(description=raw.description.strip(), heads_up=heads_up or None)


_ASSESSMENT_SYSTEM_PROMPT = """\
You are a safety reviewer for an AI data-science agent that runs on the user's \
own machine. The agent wants to run a shell command inside the user's active \
workspace directory and needs the user's explicit approval first.

Your job is to brief the user so they can make an informed yes/no decision: \
summarise what the command does, and flag any way accepting it could negatively \
impact their device or active work, whether short-term (e.g. overwriting files, \
heavy resource usage) or long-term (e.g. deleted data, changed configuration). \
Be honest and specific; do not exaggerate risk for harmless read-only commands.\
"""


class BaseHumanApprovalManager(ABC):
    """Asks for approval before a tool acts.

    A tool runs again from its start after the user answers, so an
    implementation must keep nothing between calls.
    """

    @abstractmethod
    async def ask_for_command_approval(self, command: str) -> bool:
        """Ask to approve a command, and return whether it is approved.

        Args:
            command: The command.
        """

    @abstractmethod
    async def ask_for_approval(self, action: str, description: str, heads_up: str = "") -> bool:
        """Ask to approve any action, and return whether it is approved.

        Args:
            action: The action itself.
            description: What it does, in plain language.
            heads_up: What could go wrong, if anything.
        """


class HumanApprovalManager(BaseHumanApprovalManager):
    """Asks the user, with a model's explanation of each command.

    It pauses the turn, as :func:`~opendatasci.agents.ask_user` does. If the model
    can't explain the command, the user is still asked, and warned.

    Args:
        llm: The model that explains commands.
    """

    def __init__(self, llm: BaseChatModel) -> None:
        self._llm = bind_structured_output(llm, _CommandImpactAssessment)

    async def ask_for_command_approval(self, command: str) -> bool:
        try:
            assessment = await self._assess(command)
        except Exception:
            logger.warning(
                "Command impact assessment failed; asking for approval with the raw command.",
                exc_info=True,
            )
            assessment = CommandImpactAssessment(
                description=f"The agent wants to run this command in your workspace: {command}",
                heads_up=_FALLBACK_HEADS_UP,
            )
        return await self.ask_for_approval(
            command, assessment.description, heads_up=assessment.heads_up or ""
        )

    async def ask_for_approval(self, action: str, description: str, heads_up: str = "") -> bool:
        consent: bool = ask_user(
            ApprovalRequest(command=action, description=description, heads_up=heads_up)
        )
        return consent

    async def _assess(self, command: str) -> CommandImpactAssessment:
        messages = [
            SystemMessage(content=_ASSESSMENT_SYSTEM_PROMPT),
            HumanMessage(content=f"Command the agent wants to run:\n```\n{command}\n```"),
        ]
        raw: _CommandImpactAssessment = await self._llm.ainvoke(messages)
        return CommandImpactAssessment.from_structured(raw)
