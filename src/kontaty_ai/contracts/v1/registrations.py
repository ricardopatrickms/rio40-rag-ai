"""POST /v1/registrations/colleagues — lê a lista de colegas de um cadastro e aponta nomes parecidos."""

from pydantic import BaseModel, Field, field_validator

from kontaty_ai.contracts.v1.common import FeatureRequest, FeatureResponse


class Pessoa(BaseModel):
    """Pessoa já cadastrada no mesmo hotel; `ref` é opaco (o painel sabe o que é)."""

    ref: str = Field(min_length=1, max_length=40)
    nome: str = Field(min_length=1, max_length=200)


class ColleaguesRequest(FeatureRequest):
    linhas: list[str] = Field(min_length=1, max_length=50)
    pessoas: list[Pessoa] = Field(default_factory=list, max_length=300)

    @field_validator("linhas")
    @classmethod
    def _trim(cls, items: list[str]) -> list[str]:
        return [(item or "").strip()[:500] for item in items]


class Colega(BaseModel):
    linha: int
    nome: str | None
    cpf: str | None
    whatsapp: str | None
    email: str | None
    parecidos: list[str]


class ColleaguesResponse(FeatureResponse):
    colegas: list[Colega]
