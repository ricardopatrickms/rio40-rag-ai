"""POST /v1/training/interpret (etapa 7)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.training import InterpretRequest, InterpretResponse
from kontaty_ai.features import runner, training_interpret
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/training")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/interpret", response_model=InterpretResponse)
async def interpret(body: InterpretRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, training_interpret, body)
