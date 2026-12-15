"""POST /v1/flows/branch e /v1/flows/compose (etapa 3)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from kontaty_ai.api.v1.deps import get_llm
from kontaty_ai.contracts.v1.flows import (
    FlowBranchRequest,
    FlowBranchResponse,
    FlowComposeRequest,
    FlowComposeResponse,
)
from kontaty_ai.features import flow_branch, flow_compose, runner
from kontaty_ai.llm.gemini import GeminiClient

router = APIRouter(prefix="/flows")

Llm = Annotated[GeminiClient, Depends(get_llm)]


@router.post("/branch", response_model=FlowBranchResponse)
async def branch(body: FlowBranchRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, flow_branch, body)


@router.post("/compose", response_model=FlowComposeResponse)
async def compose(body: FlowComposeRequest, llm: Llm) -> dict[str, Any]:
    return await runner.run(llm, flow_compose, body)
