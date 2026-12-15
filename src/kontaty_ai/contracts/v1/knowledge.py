"""Rotas de conhecimento (contratos-etapa-4.md no wink-crm-api)."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kontaty_ai.contracts.v1.common import UsageLine

CONTENT_MAX = 200_000


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Attachment(_Base):
    name: str = Field(default="", max_length=255)
    type: str = Field(default="", max_length=255)
    # A descrição vem do /v1/media/descriptions (até 4.000 caracteres).
    description: str | None = Field(default=None, max_length=10_000)


class IndexMaterialRequest(_Base):
    workspace_id: int = Field(ge=1)
    agent_id: int = Field(ge=1)
    material_id: int = Field(ge=1)
    version: int = Field(ge=1)
    content_hash: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    title: str = Field(max_length=255)
    category: str | None = Field(default=None, max_length=255)
    content: str = Field(max_length=CONTENT_MAX)
    attachment: Attachment | None = None
    # O contrato não pede `mode` na indexação: se vier, só vai para o trace.
    mode: Literal["on", "shadow"] = "on"


class IndexMaterialResponse(BaseModel):
    material_id: int
    version: int
    chunk_count: int
    reused: bool
    embedding_model: str
    usage: list[UsageLine]
    trace_id: str | None


class WorkspaceBody(_Base):
    workspace_id: int = Field(ge=1)


class DeletedResponse(BaseModel):
    deleted: bool = True


class SearchRequest(_Base):
    workspace_id: int = Field(ge=1)
    agent_id: int = Field(ge=1)
    mode: Literal["on", "shadow"]
    contact_ref: str | None = Field(default=None, max_length=128)
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=6, ge=1, le=20)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class SearchResult(BaseModel):
    material_id: int
    chunk_id: int
    material_version: int
    score: float
    title: str
    category: str | None
    text: str
    has_attachment: bool


class Timings(BaseModel):
    embed: int
    search: int


class SearchResponse(BaseModel):
    results: list[SearchResult]
    embedding_model: str
    usage: list[UsageLine]
    timings_ms: Timings
    trace_id: str | None


class StatsRequest(_Base):
    workspace_id: int = Field(ge=1)
    agent_id: int | None = Field(default=None, ge=1)


class MaterialStats(BaseModel):
    material_id: int
    agent_id: int | None
    version: int
    chunks: int


class StatsResponse(BaseModel):
    points: int
    materials: list[MaterialStats]
