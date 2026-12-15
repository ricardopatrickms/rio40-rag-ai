"""Campos comuns de requisição e resposta das funcionalidades da etapa 3."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Teto de texto livre de qualquer campo (mesmo do KnowledgeSummarizer::MAX_INPUT).
TEXT_MAX = 60_000


class FeatureRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    workspace_id: int = Field(ge=1)
    agent_id: int | None = Field(default=None, ge=1)
    mode: Literal["on", "shadow"]
    # Pseudônimo do contato vindo do Laravel, nunca o id cru. Só vai para o trace.
    contact_ref: str | None = Field(default=None, max_length=128)


class UsageLine(BaseModel):
    call_id: str
    # `embedding` só nas rotas de conhecimento (etapa 4).
    kind: Literal["generation", "embedding"] = "generation"
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    thoughts_tokens: int
    total_tokens: int


class FeatureResponse(BaseModel):
    usage: list[UsageLine]
    trace_id: str | None
    model: str
    prompt_version: str
