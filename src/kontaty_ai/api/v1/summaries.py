"""POST /v1/summaries/contact e /v1/summaries/company (etapa 3)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.summaries import (
    CompanySummaryRequest,
    CompanySummaryResponse,
    ContactSummaryRequest,
    ContactSummaryResponse,
)
from kontaty_ai.features import company_summary, contact_memory, runner
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/summaries")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/contact", response_model=ContactSummaryResponse)
async def contact(body: ContactSummaryRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, contact_memory, body)


@router.post("/company", response_model=CompanySummaryResponse)
async def company(body: CompanySummaryRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, company_summary, body)
