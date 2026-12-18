"""LangGraph user state schema with Pydantic runtime type validation."""

import operator
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class UserState(BaseModel):
    """Validated user profile state hydrated at the start of the RAG LangGraph flow.

    What: Holds the authenticated user's identity (`name`, `uuid`, `email`) and their
        accumulated `active_evaluations` list with runtime Pydantic validation.
    Who: Created and returned by `EntryPoint.retrieve_user_profile` after calling
        the backend profile endpoint, then consumed by downstream query-formulation,
        personalization, and evaluation-aware RAG nodes.
    """

    model_config = ConfigDict(validate_assignment=True)

    name: str = Field(..., description="Display or full name of the user.")
    uuid: str = Field(..., description="Unique user identifier.")
    email: str = Field(..., description="User email address.")
    active_evaluations: Annotated[list[str], operator.add] = Field(
        default_factory=list,
        description="Accumulated list of active long-form evaluation strings.",
    )
