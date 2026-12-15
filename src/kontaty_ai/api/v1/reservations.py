"""POST /v1/reservations/extract."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.reservations import ExtractRequest, ExtractResponse
from kontaty_ai.features import reservation_extract, runner
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/reservations")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/extract", response_model=ExtractResponse)
async def extract(body: ExtractRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, reservation_extract, body)
