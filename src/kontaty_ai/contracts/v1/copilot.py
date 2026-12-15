"""POST /v1/copilot/chat e /v1/copilot/suggest (etapa 7, contratos-etapa-7.md §2 e §3)."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from kontaty_ai.contracts.v1.common import TEXT_MAX, FeatureRequest, FeatureResponse

Section = Annotated[str, Field(max_length=TEXT_MAX)]


class Material(BaseModel):
    title: str = Field(max_length=500)
    category: str | None = Field(default=None, max_length=255)
    content: str = Field(max_length=TEXT_MAX)


class ConversationLine(BaseModel):
    who: Literal["Atendente", "Lead"]
    text: str = Field(max_length=TEXT_MAX)


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=TEXT_MAX)


class ChatContact(BaseModel):
    name: str | None = Field(default=None, max_length=255)
    status: str | None = Field(default=None, max_length=100)


class CopilotChatRequest(FeatureRequest):
    company_sections: list[Section] = Field(default_factory=list, max_length=20)
    triage_script: str | None = Field(default=None, max_length=TEXT_MAX)
    # O Laravel manda até 50 (modo `full`) ou os recuperados (`rag`).
    materials: list[Material] = Field(default_factory=list, max_length=100)
    knowledge_mode: Literal["full", "rag"] = "full"
    contact: ChatContact
    conversation: list[ConversationLine] = Field(default_factory=list, max_length=40)
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=100)
    message: str = Field(min_length=1, max_length=5000)


class SuggestContact(BaseModel):
    name: str | None = Field(default=None, max_length=255)
    first_name: str | None = Field(default=None, max_length=255)
    status: str | None = Field(default=None, max_length=100)
    is_customer: bool = False


class Situation(BaseModel):
    queue_label: str | None = Field(default=None, max_length=500)
    since_label: str = Field(max_length=100)
    hot: bool
    attending: bool
    has_conversation: bool
    last_is_ours: bool
    minutes_since_ours: int | None = Field(default=None, ge=0)


class CopilotSuggestRequest(FeatureRequest):
    company_ours: str | None = Field(default=None, max_length=TEXT_MAX)
    company_theirs: str | None = Field(default=None, max_length=TEXT_MAX)
    lead_references: str | None = Field(default=None, max_length=TEXT_MAX)
    triage_script: str | None = Field(default=None, max_length=TEXT_MAX)
    materials: list[Material] = Field(default_factory=list, max_length=100)
    knowledge_mode: Literal["full", "rag"] = "full"
    contact: SuggestContact
    orders: list[Annotated[str, Field(max_length=5000)]] = Field(default_factory=list, max_length=20)
    pipeline: list[Annotated[str, Field(max_length=1000)]] = Field(default_factory=list, max_length=20)
    summary: str | None = Field(default=None, max_length=TEXT_MAX)
    # Já renderizada pelo ContactMemory::render no Laravel (até 200 mensagens).
    conversation: str = Field(default="", max_length=200_000)
    situation: Situation
    previous: list[Annotated[str, Field(max_length=TEXT_MAX)]] = Field(default_factory=list, max_length=5)


class CopilotResponse(FeatureResponse):
    text: str
