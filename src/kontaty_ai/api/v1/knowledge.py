"""Rotas de conhecimento da etapa 4 (indexação, remoção, busca e contagem)."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.api.v1.deps import get_embedder, get_store
from kontaty_ai.contracts.v1.knowledge import (
    DeletedResponse,
    IndexMaterialRequest,
    IndexMaterialResponse,
    SearchRequest,
    SearchResponse,
    StatsRequest,
    StatsResponse,
    WorkspaceBody,
)
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.rag import indexer, search
from kontaty_ai.rag.embeddings import GeminiEmbedder
from kontaty_ai.rag.store import KnowledgeStore

log = get_logger(__name__)

router = APIRouter(prefix="/knowledge")

Store = Annotated[KnowledgeStore, Depends(get_store)]
Embedder = Annotated[GeminiEmbedder, Depends(get_embedder)]
Id = Annotated[int, Path(ge=1)]


@router.post("/materials", response_model=IndexMaterialResponse)
async def index_material(body: IndexMaterialRequest, store: Store, embedder: Embedder) -> dict[str, Any]:
    return await indexer.index_material(store, embedder, body)


@router.delete("/materials/{material_id}", response_model=DeletedResponse)
async def delete_material(material_id: Id, body: WorkspaceBody, store: Store) -> dict[str, Any]:
    await store.delete_material(body.workspace_id, material_id)
    log.info(
        "ia_conhecimento_removido", scope="material", workspace_id=body.workspace_id, material_id=material_id
    )
    return {"deleted": True}


@router.delete("/agents/{agent_id}", response_model=DeletedResponse)
async def delete_agent(agent_id: Id, body: WorkspaceBody, store: Store) -> dict[str, Any]:
    await store.delete_agent(body.workspace_id, agent_id)
    log.info("ia_conhecimento_removido", scope="agent", workspace_id=body.workspace_id, agent_id=agent_id)
    return {"deleted": True}


@router.delete("/workspaces/{workspace_id}", response_model=DeletedResponse)
async def delete_workspace(workspace_id: Id, body: WorkspaceBody, store: Store) -> dict[str, Any]:
    if workspace_id != body.workspace_id:
        raise ServiceError(422, "invalid_request", "workspace_id do caminho difere do corpo", False)
    await store.delete_workspace(workspace_id)
    log.info("ia_conhecimento_removido", scope="workspace", workspace_id=workspace_id)
    return {"deleted": True}


@router.post("/search", response_model=SearchResponse)
async def search_knowledge(body: SearchRequest, store: Store, embedder: Embedder) -> dict[str, Any]:
    return await search.search(store, embedder, body)


@router.post("/stats", response_model=StatsResponse)
async def stats(body: StatsRequest, store: Store) -> dict[str, Any]:
    materials = await store.material_versions(body.workspace_id, body.agent_id)
    return {"points": sum(m["chunks"] for m in materials), "materials": materials}
