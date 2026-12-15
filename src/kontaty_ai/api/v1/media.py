"""POST /v1/media/transcriptions e /v1/media/descriptions (etapa 3)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.media import (
    DescriptionRequest,
    DescriptionResponse,
    TranscriptionRequest,
    TranscriptionResponse,
)
from kontaty_ai.features import file_description, runner, transcription
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/media")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/transcriptions", response_model=TranscriptionResponse)
async def transcribe(body: TranscriptionRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, transcription, body)


@router.post("/descriptions", response_model=DescriptionResponse)
async def describe(body: DescriptionRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, file_description, body)
