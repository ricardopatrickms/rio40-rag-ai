"""POST /v1/reviews/conversations (etapa 7, contratos-etapa-7.md §4).

O corpo segue o que o Laravel manda de fato (AgentReviewer::reviewData +
transcript, max_findings e known_names): `agent` com os campos do roteiro,
`materials` e `trained` à parte e `avoid` (sugestões a não repetir).
"""

from typing import Annotated, Any

from pydantic import BaseModel, Field

from kontaty_ai.contracts.v1.common import TEXT_MAX, FeatureRequest, FeatureResponse


class CollectField(BaseModel):
    label: str = Field(max_length=500)
    required: bool = False


class ReviewAgent(BaseModel):
    name: str = Field(max_length=255)
    objective: str | None = Field(default=None, max_length=TEXT_MAX)
    script: str | None = Field(default=None, max_length=TEXT_MAX)
    collect_fields: list[CollectField] = Field(default_factory=list, max_length=100)
    qualify_criteria: str | None = Field(default=None, max_length=TEXT_MAX)


class ReviewMaterial(BaseModel):
    id: int
    title: str = Field(max_length=500)
    category: str | None = Field(default=None, max_length=255)
    content: str = Field(max_length=TEXT_MAX)


class TrainedGuidance(BaseModel):
    id: int
    title: str = Field(max_length=4000)
    content: str = Field(max_length=TEXT_MAX)


class ReviewRequest(FeatureRequest):
    agent: ReviewAgent
    materials: list[ReviewMaterial] = Field(default_factory=list, max_length=500)
    trained: list[TrainedGuidance] = Field(default_factory=list, max_length=500)
    avoid: list[Annotated[str, Field(max_length=2000)]] = Field(default_factory=list, max_length=100)
    transcript: str = Field(min_length=1, max_length=200_000)
    max_findings: int = Field(ge=1, le=50)
    # Só para o mascaramento do trace; nunca entra no prompt.
    known_names: list[Annotated[str, Field(max_length=200)]] = Field(default_factory=list, max_length=20)


class ReviewResponse(FeatureResponse):
    veredito: str
    nota: int
    achados: list[dict[str, Any]]
