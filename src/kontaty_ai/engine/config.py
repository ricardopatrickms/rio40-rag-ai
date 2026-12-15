"""Config do agente (contrato da etapa 5, `schema_version` 1), só leitura.

Campos desconhecidos são ignorados (o Laravel pode acrescentar coisas sem
quebrar o motor). Os valores fora do catálogo caem no padrão mais seguro.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FieldType = Literal[
    "text",
    "name",
    "email",
    "phone",
    "cpf",
    "cnpj",
    "cep",
    "date",
    "number",
    "boolean",
    "option",
    "url",
    "slot",
]
FIELD_TYPES: set[str] = set(FieldType.__args__)  # type: ignore[attr-defined]


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")


class FieldValidation(_Base):
    options: list[str] = Field(default_factory=list)
    min: float | None = None
    max: float | None = None
    max_length: int | None = None


class IntentField(_Base):
    key: str
    label: str
    type: str = "text"
    required: bool = False
    position: int = 0
    validation: FieldValidation | None = None
    max_attempts: int = Field(default=3, ge=1, le=5)
    on_max_attempts: Literal["handoff", "skip", "end_intent"] = "handoff"
    on_decline: Literal["explain_once", "handoff", "end_intent", "skip"] = "explain_once"
    ask_templates: list[str] = Field(default_factory=list)
    invalid_templates: list[str] = Field(default_factory=list)
    sensitive: bool = False
    maps_to: str | None = "lead.fields"

    @field_validator("type")
    @classmethod
    def _type(cls, v: str) -> str:
        return v if v in FIELD_TYPES else "text"

    @field_validator("on_max_attempts", mode="before")
    @classmethod
    def _oma(cls, v: Any) -> Any:
        return v if v in ("handoff", "skip", "end_intent") else "handoff"

    @field_validator("on_decline", mode="before")
    @classmethod
    def _od(cls, v: Any) -> Any:
        return v if v in ("explain_once", "handoff", "end_intent", "skip") else "explain_once"

    @property
    def options(self) -> list[str]:
        return list(self.validation.options) if self.validation else []


class CompletionCriteria(_Base):
    type: Literal["required_fields", "tool_success", "never"] = "required_fields"
    tool: str | None = None


class Action(_Base):
    action: str
    args: dict[str, Any] = Field(default_factory=dict)


class HandoffRules(_Base):
    on_request: bool = True
    on_urgency: bool = False
    sector_id: int | None = None
    keywords: list[str] = Field(default_factory=list)


class Intent(_Base):
    key: str
    name: str = ""
    description: str = ""
    examples: list[str] = Field(default_factory=list)
    priority: int = 500
    is_default: bool = False
    completion_criteria: CompletionCriteria = Field(default_factory=CompletionCriteria)
    allowed_tools: list[str] = Field(default_factory=list)
    on_complete_actions: list[Action] = Field(default_factory=list)
    handoff_rules: HandoffRules = Field(default_factory=HandoffRules)
    # Ainda vem no contrato, mas não transfere mais (autonomia controlada):
    # conversa longa não é motivo para passar a um humano.
    max_turns: int = Field(default=0, ge=0, le=50)
    reply_mode: Literal["always_generate", "template_when_possible"] = "always_generate"
    origin: str = "converted"
    fields: list[IntentField] = Field(default_factory=list)

    @field_validator("reply_mode", mode="before")
    @classmethod
    def _rm(cls, v: Any) -> Any:
        return v if v in ("always_generate", "template_when_possible") else "always_generate"

    @field_validator("fields")
    @classmethod
    def _ordered(cls, v: list[IntentField]) -> list[IntentField]:
        return sorted(v, key=lambda f: f.position)

    def field(self, key: str) -> IntentField | None:
        return next((f for f in self.fields if f.key == key), None)

    def action(self, name: str) -> Action | None:
        return next((a for a in self.on_complete_actions if a.action == name), None)

    @property
    def is_scheduling(self) -> bool:
        return any(f.type == "slot" for f in self.fields) or self.action("book_slot") is not None


class Scheduling(_Base):
    enabled: bool = False
    invite_email: bool = False
    calendar: str = "default"


class Qualification(_Base):
    enabled: bool = False
    criteria: str = ""


class FieldsCapability(_Base):
    """Atualizar contato (`name`, `email`) ou lead (rótulos dos campos)."""

    enabled: bool = False
    fields: list[str] = Field(default_factory=list)

    @field_validator("fields", mode="before")
    @classmethod
    def _fields(cls, v: Any) -> Any:
        return [str(x) for x in v if str(x).strip()] if isinstance(v, list) else []


class OrdersCapability(_Base):
    enabled: bool = False


class StageRef(_Base):
    id: int
    name: str = ""
    pipeline: str = ""


class PipelineCapability(_Base):
    enabled: bool = False
    stage_ids: list[int] = Field(default_factory=list)
    # Nomes das etapas marcadas, para o modelo saber o que cada uma é.
    stages: list[StageRef] = Field(default_factory=list)


class ConversationCapability(_Base):
    """Conversar e tirar dúvidas. Desligada, o agente só atende as intenções
    configuradas: mensagem fora delas vai para a equipe sem resposta da IA."""

    enabled: bool = True
    send_attachments: bool = True


class Capabilities(_Base):
    conversation: ConversationCapability = Field(default_factory=ConversationCapability)
    qualification: Qualification = Field(default_factory=Qualification)
    scheduling: Scheduling = Field(default_factory=Scheduling)
    contact_update: FieldsCapability = Field(default_factory=FieldsCapability)
    lead_update: FieldsCapability = Field(default_factory=FieldsCapability)
    orders: OrdersCapability = Field(default_factory=OrdersCapability)
    pipeline: PipelineCapability = Field(default_factory=PipelineCapability)


class Permissions(_Base):
    """O que o agente pode fazer (CapabilityCompiler do Laravel): ações com os
    argumentos permitidos e as ferramentas de leitura liberadas.

    Ligar uma capacidade é permitir, não obrigar: o modelo e o plano propõem,
    o código confere aqui antes de devolver a ação ao Laravel.
    """

    actions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tools: list[str] = Field(default_factory=list)

    @field_validator("actions", mode="before")
    @classmethod
    def _actions(cls, v: Any) -> Any:
        # PHP serializa array vazio como lista: `[]` vale `{}`.
        if not isinstance(v, dict):
            return {}
        return {str(k): (a if isinstance(a, dict) else {}) for k, a in v.items()}

    @field_validator("tools", mode="before")
    @classmethod
    def _tools(cls, v: Any) -> Any:
        return [str(t) for t in v] if isinstance(v, list) else []


class ContextBlock(_Base):
    """Unidade do roteiro ou do perfil da empresa, já classificada (engine/context_blocks.py)."""

    id: str
    source: str = "persona"
    kind: str = "regra"
    when: list[str] = Field(default_factory=list)
    text: str = ""
    heading: str | None = None


class AgentConfig(_Base):
    version: int
    schema_version: int = 1
    workspace_id: int
    agent_id: int
    name: str = ""
    objective: str = ""
    persona: str = ""
    company_summary: str = ""
    # Vazio = agente ainda não classificado: o motor manda o roteiro inteiro.
    context_blocks: list[ContextBlock] = Field(default_factory=list)
    capabilities: Capabilities = Field(default_factory=Capabilities)
    handoff: dict[str, Any] = Field(default_factory=dict)
    intents: list[Intent] = Field(default_factory=list)
    # Ausente = config de antes das capacidades: vale o que as intenções pedem.
    permissions: Permissions | None = None

    @field_validator("intents")
    @classmethod
    def _by_priority(cls, v: list[Intent]) -> list[Intent]:
        return sorted(v, key=lambda i: i.priority)

    def intent(self, key: str | None) -> Intent | None:
        return next((i for i in self.intents if i.key == key), None) if key else None

    @property
    def default_intent(self) -> Intent | None:
        return next((i for i in self.intents if i.is_default), None) or (
            self.intents[-1] if self.intents else None
        )

    @property
    def default_key(self) -> str | None:
        d = self.default_intent
        return d.key if d else None

    @property
    def blocks(self) -> list[dict[str, Any]]:
        return [b.model_dump() for b in self.context_blocks if b.text.strip()]

    @property
    def has_scheduling(self) -> bool:
        return self.capabilities.scheduling.enabled or any(i.is_scheduling for i in self.intents)
