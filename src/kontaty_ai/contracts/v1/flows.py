"""POST /v1/flows/branch e /v1/flows/compose."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from kontaty_ai.contracts.v1.common import TEXT_MAX, FeatureRequest, FeatureResponse


class BranchOption(BaseModel):
    label: str = Field(default="", max_length=500)
    description: str | None = Field(default="", max_length=2000)


class FlowBranchRequest(FeatureRequest):
    # O contrato fala em até 1500 caracteres: o corte é feito aqui, como no
    # antigo (mb_substr(trim(...), 0, 1500)), em vez de recusar a pergunta.
    question: str | None = Field(default=None, max_length=TEXT_MAX)
    reply: str = Field(min_length=1, max_length=TEXT_MAX)
    options: list[BranchOption] = Field(min_length=1, max_length=20)


class FlowBranchResponse(FeatureResponse):
    responds: bool
    option: int


class LeadField(BaseModel):
    label: str = Field(max_length=200)
    value: str = Field(max_length=5000)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=TEXT_MAX)


class FlowComposeRequest(FeatureRequest):
    lead_first_name: str = Field(min_length=1, max_length=200)
    lead_fields: list[LeadField] = Field(default_factory=list, max_length=100)
    company_sections: list[Annotated[str, Field(max_length=TEXT_MAX)]] = Field(
        default_factory=list, max_length=20
    )
    campaign_context: str | None = Field(default=None, max_length=TEXT_MAX)
    # Pode vir vazio (passo sem conteúdo): o antigo manda a seção mesmo assim.
    step_instruction: str = Field(max_length=TEXT_MAX)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)


class FlowComposeResponse(FeatureResponse):
    text: str
