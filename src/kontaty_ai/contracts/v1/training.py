"""POST /v1/training/interpret (etapa 7, contratos-etapa-7.md §5)."""

from typing import Literal

from pydantic import Field

from kontaty_ai.contracts.v1.common import FeatureRequest, FeatureResponse


class InterpretRequest(FeatureRequest):
    # Limites da validação do AgentTrainingController::interpret.
    observation: str = Field(min_length=1, max_length=4000)
    question: str | None = Field(default=None, max_length=4000)
    reply: str | None = Field(default=None, max_length=8000)
    before: str | None = Field(default=None, max_length=4000)


class InterpretResponse(FeatureResponse):
    gatilho: str
    tipo: Literal["fala", "situacao"]
    orientacao: str
