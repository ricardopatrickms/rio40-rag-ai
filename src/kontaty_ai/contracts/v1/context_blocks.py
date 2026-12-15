"""POST /v1/agents/context-blocks: roteiro e perfil da empresa viram blocos classificados."""

from typing import Literal

from pydantic import BaseModel, Field

from kontaty_ai.contracts.v1.common import TEXT_MAX, FeatureRequest, FeatureResponse


class ContextBlocksRequest(FeatureRequest):
    persona: str = Field(default="", max_length=TEXT_MAX)
    company_summary: str = Field(default="", max_length=TEXT_MAX)
    objective: str = Field(default="", max_length=TEXT_MAX)


class ContextBlock(BaseModel):
    id: str
    source: Literal["persona", "company"]
    kind: Literal["identidade", "tom", "regra", "orientacao"]
    when: list[str]
    text: str
    heading: str | None = None


class ContextBlocksResponse(FeatureResponse):
    blocks: list[ContextBlock]
