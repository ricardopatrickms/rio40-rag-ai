"""POST /v1/copilot/chat e /v1/copilot/suggest (etapa 7)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.copilot import CopilotChatRequest, CopilotResponse, CopilotSuggestRequest
from kontaty_ai.features import copilot_chat, copilot_suggest, runner
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/copilot")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/chat", response_model=CopilotResponse)
async def chat(body: CopilotChatRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, copilot_chat, body)


@router.post("/suggest", response_model=CopilotResponse)
async def suggest(body: CopilotSuggestRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, copilot_suggest, body)
