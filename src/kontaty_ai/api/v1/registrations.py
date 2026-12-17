"""POST /v1/registrations/colleagues."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.registrations import ColleaguesRequest, ColleaguesResponse
from kontaty_ai.features import colleagues_check, runner
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/registrations")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/colleagues", response_model=ColleaguesResponse)
async def colleagues(body: ColleaguesRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, colleagues_check, body)
