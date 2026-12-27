from typing import cast

from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from opendatasci.entities.providers import SECONDARY_MAX_TOKENS


def create_gemini_model(
    model: str,
    *,
    google_api_key: SecretStr | None,
    secondary: bool = False,
) -> BaseChatModel:
    """Instantiate a ``ChatGoogleGenerativeAI`` model via the Gemini API."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    return cast(
        BaseChatModel,
        ChatGoogleGenerativeAI(
            model=model,
            google_api_key=google_api_key,
            max_output_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        ),
    )


def create_vertexai_model(
    model: str,
    *,
    google_cloud_project: str | None,
    google_cloud_location: str | None,
    secondary: bool = False,
) -> BaseChatModel:
    """Instantiate a ``ChatVertexAI`` model via Google Cloud Vertex AI."""
    from langchain_google_vertexai import ChatVertexAI

    return cast(
        BaseChatModel,
        ChatVertexAI(
            model=model,
            project=google_cloud_project,
            location=google_cloud_location,
            max_output_tokens=SECONDARY_MAX_TOKENS if secondary else None,
        ),
    )
