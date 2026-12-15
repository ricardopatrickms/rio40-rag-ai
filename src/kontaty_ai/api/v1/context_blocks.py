"""POST /v1/agents/context-blocks."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.context_blocks import ContextBlocksRequest, ContextBlocksResponse
from kontaty_ai.features import context_blocks, runner
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/agents")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/context-blocks", response_model=ContextBlocksResponse)
async def classify(body: ContextBlocksRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, context_blocks, body)
