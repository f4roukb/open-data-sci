"""What OpenDataSci asks a model for itself never shows as the agent's message.

Through LangChain's real event stream, since it is what carries the model's tags.
"""

from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda

from opendatasci.configs import OpenDataSciConfig
from opendatasci.models import factory
from opendatasci.streaming.events import TokenEvent
from opendatasci.streaming.processors import AgentTurnStreamProcessor


@pytest.mark.parametrize(
    ("create", "shown"),
    [(factory.create_model, True), (factory.create_secondary_model, False)],
)
async def test_only_the_primary_model_speaks_to_the_user(create, shown) -> None:
    fake = GenericFakeChatModel(messages=iter([AIMessage(content='{"description": "Deletes it"}')]))
    with patch.object(factory, "import_function", return_value=lambda config, secondary: fake):
        llm = create(OpenDataSciConfig(provider="anthropic"))
    chain = llm | JsonOutputParser()  # as structured output is parsed

    async def call_model(_: str) -> dict:
        return await chain.ainvoke("assess this")

    processor = AgentTurnStreamProcessor()
    events = [
        out
        async for event in RunnableLambda(call_model).astream_events("go", version="v2")
        for out in processor.process_event(event)
    ]

    text = "".join(event.content for event in events if isinstance(event, TokenEvent))
    assert ("Deletes it" in text) is shown
