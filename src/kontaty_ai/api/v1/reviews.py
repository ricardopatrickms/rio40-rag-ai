"""POST /v1/reviews/conversations (etapa 7)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.reviews import ReviewRequest, ReviewResponse
from kontaty_ai.features import review, runner
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/reviews")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/conversations", response_model=ReviewResponse)
async def conversations(body: ReviewRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, review, body)
