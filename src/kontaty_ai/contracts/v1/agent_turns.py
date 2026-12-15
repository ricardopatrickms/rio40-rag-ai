"""Turno do atendimento (contratos-etapa-6.md no wink-crm-api)."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from kontaty_ai.contracts.v1.common import TEXT_MAX, UsageLine


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class TurnMessage(_Base):
    id: int | str | None = None
    text: str | None = Field(default=None, max_length=TEXT_MAX)
    button_id: str | None = Field(default=None, max_length=500)
    at: str | None = None


class HistoryItem(_Base):
    role: Literal["user", "assistant", "human"]
    text: str = Field(default="", max_length=TEXT_MAX)
    at: str | None = None


class TurnEvent(BaseModel):
    # Eventos vêm com campos por tipo (delivery, action_result): guarda todos.
    model_config = ConfigDict(extra="allow")
    type: str = Field(max_length=50)


class Slot(_Base):
    start: str = Field(max_length=64)
    label: str = Field(default="", max_length=200)


class LeadFieldValue(_Base):
    label: str = Field(max_length=200)
    value: Any = None


class LeadInfo(_Base):
    status: str | None = None
    fields: list[LeadFieldValue] = Field(default_factory=list, max_length=200)


class ContactInfo(_Base):
    name: str | None = Field(default=None, max_length=300)
    email: str | None = Field(default=None, max_length=300)


class TurnContext(_Base):
    now: str | None = None
    first_contact: bool = False
    engaged: bool = False
    lead: LeadInfo = Field(default_factory=LeadInfo)
    contact: ContactInfo = Field(default_factory=ContactInfo)
    slots: list[Slot] = Field(default_factory=list, max_length=50)
    booked_at: str | None = None
    meet_link: str | None = None
    origin: str | None = Field(default=None, max_length=5000)
    media_only_count: int = 0
    max_tokens: int = Field(default=30_000, ge=1)


class Knowledge(_Base):
    """Limites da busca do turno (engine/context.py). Tudo opcional: sem valor,
    vale o padrão calibrado do motor. `mode` e `k` ficaram do contrato antigo e
    são ignorados (a busca é sempre por semelhança)."""

    mode: str | None = None
    k: int | None = None
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    rel_delta: float | None = Field(default=None, ge=0.0, le=1.0)
    candidates: int | None = Field(default=None, ge=1, le=20)
    max_items: int | None = Field(default=None, ge=1, le=20)
    max_chars: int | None = Field(default=None, ge=200, le=20_000)


class AgentTurnRequest(_Base):
    turn_id: str = Field(min_length=1, max_length=100)
    thread_id: str = Field(min_length=1, max_length=200)
    workspace_id: int = Field(ge=1)
    agent_id: int = Field(ge=1)
    contact_ref: str | None = Field(default=None, max_length=128)
    config_version: int = Field(ge=1)
    mode: Literal["on", "shadow"] = "on"
    scope_token: str = Field(min_length=1, max_length=4000)
    messages: list[TurnMessage] = Field(default_factory=list, max_length=50)
    history: list[HistoryItem] = Field(default_factory=list, max_length=60)
    events: list[TurnEvent] = Field(default_factory=list, max_length=100)
    context: TurnContext = Field(default_factory=TurnContext)
    knowledge: Knowledge = Field(default_factory=Knowledge)


class SimulationRequest(AgentTurnRequest):
    turn_id: str | None = Field(default=None, max_length=100)  # type: ignore[assignment]
    # O estado devolvido pela simulação anterior (`state_blob`).
    state: dict[str, Any] | None = None
    state_blob: dict[str, Any] | None = None
    # Devolve em `debug.prompts` o texto exato mandado ao modelo em cada etapa.
    # Só existe na simulação: turno real nunca devolve prompt.
    capture_prompts: bool = False


class ActionResult(_Base):
    idempotency_key: str = Field(max_length=200)
    status: Literal["succeeded", "failed"]
    result: dict[str, Any] = Field(default_factory=dict)


class ResumeContext(_Base):
    slots: list[Slot] | None = None


class ResumeRequest(_Base):
    turn_id: str | None = Field(default=None, max_length=100)
    results: list[ActionResult] = Field(default_factory=list, max_length=20)
    context: ResumeContext = Field(default_factory=ResumeContext)


class AcceptRequest(_Base):
    turn_id: str | None = Field(default=None, max_length=100)
    checkpoint_id: str = Field(min_length=1, max_length=100)


class DiscardRequest(_Base):
    turn_id: str | None = Field(default=None, max_length=100)
    reason: str | None = Field(default=None, max_length=200)


class OkResponse(BaseModel):
    ok: bool = True


# Resposta ------------------------------------------------------------------------


class Reply(BaseModel):
    text: str
    attachment_id: int | None = None
    source: Literal["generated", "template"]
    template_key: str | None = None


class ProposedAction(BaseModel):
    name: str
    args: dict[str, Any]
    idempotency_key: str
    kind: Literal["local", "external"]
    requires_result: bool


class FieldValue(BaseModel):
    key: str
    label: str
    value: str
    maps_to: str | None = None


class QualificationOut(BaseModel):
    decision: Literal["indefinido", "qualificado", "desqualificado"]
    reason: str | None = None


class StateSummary(BaseModel):
    intent: str | None
    step: str
    pending: list[str]
    invalid: list[str]
    attempts: dict[str, int]
    completed: list[str]


class RetrievalItem(BaseModel):
    material_id: int
    score: float | None = None


class AgentTurnResponse(BaseModel):
    turn_id: str
    thread_id: str
    status: Literal["replied", "awaiting_actions", "handoff", "ignored", "silent"]
    reply: Reply | None
    handling: Literal["reply", "verify_later", "ignore"]
    actions: list[ProposedAction]
    fields: list[FieldValue]
    qualification: QualificationOut
    state: StateSummary
    retrieval: list[RetrievalItem]
    # O que foi mandado ao modelo e por quê: estratégia de busca, blocos com
    # origem e tamanho, documentos com nota (incluídos e descartados), tokens
    # por etapa. Sem texto do cliente.
    context: dict[str, Any] = Field(default_factory=dict)
    plan: str | None
    handoff_reason: str | None = None
    llm_calls: int
    usage: list[UsageLine]
    trace_id: str | None
    config_version: int
    checkpoint_id: str | None


class SimulationResponse(AgentTurnResponse):
    state_blob: dict[str, Any]
    debug: dict[str, Any]


class ThreadResponse(BaseModel):
    thread_id: str
    workspace_id: int
    agent_id: int | None
    accepted_checkpoint_id: str | None
    accepted_turn_id: str | None
    pending_turn_id: str | None
    status: str
    last_activity_at: str | None
    state: dict[str, Any] | None


class DeletedThreadResponse(BaseModel):
    deleted: bool = True
