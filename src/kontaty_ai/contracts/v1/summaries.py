"""POST /v1/summaries/contact e /v1/summaries/company."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from kontaty_ai.contracts.v1.common import TEXT_MAX, FeatureRequest, FeatureResponse


class ContactMessage(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    at: str = Field(max_length=20)
    from_: Literal["us", "contact"] = Field(alias="from")
    text: str = Field(max_length=TEXT_MAX)


class ContactSummaryRequest(FeatureRequest):
    previous_summary: str | None = Field(default=None, max_length=TEXT_MAX)
    messages: list[ContactMessage] = Field(min_length=1, max_length=200)
    # Só para o mascaramento do trace; nunca entra no prompt.
    known_names: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=20)


class ContactSummaryResponse(FeatureResponse):
    summary: str


class CompanySummaryRequest(FeatureRequest):
    kind: Literal["own", "lead"]
    name: str | None = Field(default=None, max_length=255)
    text: str = Field(min_length=1, max_length=TEXT_MAX)


class CompanySummaryResponse(FeatureResponse):
    summary: str
