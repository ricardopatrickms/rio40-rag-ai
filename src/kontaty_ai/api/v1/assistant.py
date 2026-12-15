"""POST /v1/assistant/turns e /v1/assistant/turns/{turn_id}/resume (etapa 7)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.assistant import (
    AssistantResumeRequest,
    AssistantTurnRequest,
    AssistantTurnResponse,
)
from kontaty_ai.features import assistant
from kontaty_ai.llm.gemini import GeminiClient
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.persistence import db
from kontaty_ai.persistence.assistant_turns import AssistantTurnStore
from kontaty_ai.persistence.checkpointer import make_serde
from kontaty_ai.settings import get_settings

log = get_logger(__name__)

router = APIRouter(prefix="/assistant")

Llm = Annotated[GeminiClient, Depends(get_llm)]


def get_assistant_store(request: Request) -> AssistantTurnStore | None:
    """Estado cifrado entre as rodadas, criado na primeira vez; None sem Postgres ou sem chave.

    A sombra não precisa dele; o modo `on` só precisa quando o modelo pede
    ferramenta (aí a falta vira 503 `not_configured`).
    """
    store = getattr(request.app.state, "assistant_turns", None)
    if store is None:
        try:
            store = AssistantTurnStore(db.pool(), make_serde(get_settings()))
        except RuntimeError as exc:
            log.error("estado_do_assistente_indisponivel", error_type=type(exc).__name__)
            return None
        request.app.state.assistant_turns = store
    return store


Store = Annotated[AssistantTurnStore | None, Depends(get_assistant_store)]


@router.post("/turns", response_model=AssistantTurnResponse)
async def turns(body: AssistantTurnRequest, llm: Llm, store: Store) -> dict[str, Any]:
    return await assistant.start(llm, store, body)


@router.post("/turns/{turn_id}/resume", response_model=AssistantTurnResponse)
async def resume(turn_id: str, body: AssistantResumeRequest, llm: Llm, store: Store) -> dict[str, Any]:
    if store is None:
        raise ServiceError(503, "not_configured", "Estado do assistente indisponível", True)
    return await assistant.resume(llm, store, turn_id, body)
