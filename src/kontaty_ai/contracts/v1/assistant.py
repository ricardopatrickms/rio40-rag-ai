"""POST /v1/assistant/turns e /v1/assistant/turns/{turn_id}/resume (etapa 7, §6).

`tools` e `contents` chegam no formato do Gemini e seguem como vieram: o
serviço não conhece as ferramentas nem reescreve o histórico.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from kontaty_ai.contracts.v1.common import FeatureResponse

TurnId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


class PromptVars(BaseModel):
    workspace_name: str | None = Field(default=None, max_length=255)
    company_ours: str | None = Field(default=None, max_length=60_000)
    can_prospect: bool = False


class AssistantTurnRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turn_id: TurnId
    workspace_id: int = Field(ge=1)
    # Pseudônimo do usuário vindo do Laravel (RemoteAssistant::userRef).
    user_ref: str | None = Field(default=None, max_length=128)
    mode: Literal["on", "shadow"]
    prompt_vars: PromptVars
    tools: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    # Até 12 turnos do histórico, com ações reconstruídas (functionCall +
    # functionResponse) e a mensagem atual por último.
    contents: list[dict[str, Any]] = Field(min_length=1, max_length=200)


class ToolResult(BaseModel):
    call_id: str = Field(min_length=1, max_length=64)
    name: str = Field(max_length=200)
    response: dict[str, Any]


class AssistantResumeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    turn_id: TurnId
    results: list[ToolResult] = Field(min_length=1, max_length=50)


class ToolCall(BaseModel):
    call_id: str
    name: str
    args: dict[str, Any]


class AssistantTurnResponse(FeatureResponse):
    status: Literal["replied", "awaiting_tools"]
    # Com `replied`, o texto final (pode ser vazio). Com `awaiting_tools`, o
    # texto que veio junto com as chamadas, se houver (a sombra compara).
    text: str | None
    calls: list[ToolCall]
    round: int
