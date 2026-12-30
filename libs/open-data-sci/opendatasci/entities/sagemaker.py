"""The Amazon SageMaker Unified Studio project the desktop agent may run notebooks in."""

from pydantic import Field

from opendatasci._utils.pydantic_utils import FrozenStrictBaseModel


class SageMakerProjectSpec(FrozenStrictBaseModel):
    """Which project, and the AWS profile to reach it with (``None``: the default
    credentials). The IDs are in the project's details in Unified Studio."""

    domain_id: str = Field(pattern=r"^dzd[-_][a-zA-Z0-9_-]{1,36}$")
    project_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,36}$")
    region: str = Field(min_length=1)
    profile: str | None = None
