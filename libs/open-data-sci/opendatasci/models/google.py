from typing import cast

from langchain_core.language_models import BaseChatModel

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import SECONDARY_MAX_TOKENS


def create_gemini_model(config: OpenDataSciConfig, *, secondary: bool = False) -> BaseChatModel:
    """Instantiate a ``ChatGoogleGenerativeAI`` model via the Gemini API."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return cast(
        BaseChatModel,
        ChatGoogleGenerativeAI(
            model=config.secondary_model if secondary else config.model,
            google_api_key=config.google_api_key,
            max_output_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        ),
    )


def create_vertexai_model(config: OpenDataSciConfig, *, secondary: bool = False) -> BaseChatModel:
    """Instantiate a ``ChatVertexAI`` model via Google Cloud Vertex AI."""
    from langchain_google_vertexai import ChatVertexAI

    return cast(
        BaseChatModel,
        ChatVertexAI(
            model=config.secondary_model if secondary else config.model,
            project=config.google_cloud_project,
            location=config.google_cloud_location,
            max_output_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        ),
    )
