"""Rotas do motor de atendimento (etapa 6): turnos, resume, aceite, threads e simulação."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, Request

from kontaty_ai.contracts.v1.agent_turns import (
    AcceptRequest,
    AgentTurnRequest,
    AgentTurnResponse,
    DeletedThreadResponse,
    DiscardRequest,
    OkResponse,
    ResumeRequest,
    SimulationRequest,
    SimulationResponse,
    ThreadResponse,
)
from kontaty_ai.engine.runtime import TurnRuntime
from kontaty_ai.persistence import db

router = APIRouter()


def get_runtime(request: Request) -> TurnRuntime:
    """Montado a cada requisição a partir do que a subida criou (os testes trocam peças no app.state)."""
    state = request.app.state
    try:
        pool = db.pool()
    except RuntimeError:
        pool = None
    return TurnRuntime(
        pool=pool,
        checkpointer=getattr(state, "checkpointer", None),
        llm=state.gemini,
        embedder=state.embedder,
        store=state.knowledge_store,
        laravel=state.laravel,
    )


Runtime = Annotated[TurnRuntime, Depends(get_runtime)]
TurnId = Annotated[str, Path(min_length=1, max_length=100)]
ThreadId = Annotated[str, Path(min_length=1, max_length=200)]
WorkspaceId = Annotated[int, Query(ge=1)]


@router.post("/agent-turns", response_model=AgentTurnResponse)
async def agent_turn(body: AgentTurnRequest, runtime: Runtime) -> dict[str, Any]:
    return await runtime.run_turn(body)


@router.post("/agent-turns/{turn_id}/resume", response_model=AgentTurnResponse)
async def resume(turn_id: TurnId, body: ResumeRequest, runtime: Runtime) -> dict[str, Any]:
    return await runtime.resume(turn_id, body)


@router.post("/agent-turns/{turn_id}/accept", response_model=OkResponse)
async def accept(turn_id: TurnId, body: AcceptRequest, runtime: Runtime) -> dict[str, Any]:
    await runtime.accept(turn_id, body.checkpoint_id)
    return {"ok": True}


@router.post("/agent-turns/{turn_id}/discard", response_model=OkResponse)
async def discard(turn_id: TurnId, body: DiscardRequest, runtime: Runtime) -> dict[str, Any]:
    await runtime.discard(turn_id)
    return {"ok": True}


@router.get("/threads/{thread_id}", response_model=ThreadResponse)
async def get_thread(thread_id: ThreadId, workspace_id: WorkspaceId, runtime: Runtime) -> dict[str, Any]:
    return await runtime.get_thread(thread_id, workspace_id)


@router.delete("/threads/{thread_id}", response_model=DeletedThreadResponse)
async def delete_thread(thread_id: ThreadId, workspace_id: WorkspaceId, runtime: Runtime) -> dict[str, Any]:
    await runtime.delete_thread(thread_id, workspace_id)
    return {"deleted": True}


@router.post("/simulations/turns", response_model=SimulationResponse)
async def simulate(body: SimulationRequest, runtime: Runtime) -> dict[str, Any]:
    return await runtime.simulate(body)
