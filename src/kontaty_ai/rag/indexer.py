"""Indexação de um material (POST /v1/knowledge/materials, feature `knowledge_index`).

Ordem do contrato da etapa 4:
1. mesmo material, versão, hash e modelo já gravados: devolve `reused`, sem
   chamar o Gemini;
2. versão maior já gravada: 409 `stale_version`;
3. senão: embeddings em lotes de até 100, upsert (wait=true) e só depois
   apaga o resto do material no mesmo workspace.

No Langfuse vão só ids, contagens e tokens: nunca o texto do material.
"""

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.contracts.v1.knowledge import IndexMaterialRequest
from kontaty_ai.observability.feature_trace import observe_feature
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.rag.chunker import Chunk, TooManyChunks, build_chunks
from kontaty_ai.rag.embeddings import GeminiEmbedder
from kontaty_ai.rag.store import KnowledgeStore, NewPoint
from kontaty_ai.settings import Settings, get_settings

log = get_logger(__name__)

FEATURE = "knowledge_index"
POINT_NAMESPACE = uuid.UUID("6f1c2d9e-3b0a-5c4e-9f7d-2a8b1e0c4d53")
SOURCE = "material"


def point_id(workspace_id: int, agent_id: int, material_id: int, version: int, chunk_id: int) -> str:
    """Id determinístico: reenviar a mesma versão sobrescreve em vez de duplicar."""
    return str(uuid.uuid5(POINT_NAMESPACE, f"{workspace_id}:{agent_id}:{material_id}:{version}:{chunk_id}"))


def stale_version() -> ServiceError:
    return ServiceError(409, "stale_version", "Já existe uma versão mais nova deste material", False)


def chunks_for(req: IndexMaterialRequest, settings: Settings) -> list[Chunk]:
    try:
        return build_chunks(
            title=req.title,
            category=req.category,
            content=req.content,
            attachment_description=req.attachment.description if req.attachment else None,
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
        )
    except TooManyChunks as exc:
        raise ServiceError(422, "invalid_request", f"Material grande demais: {exc}", False) from exc


def _payload(req: IndexMaterialRequest, chunk: Chunk, model: str, indexed_at: str) -> dict[str, Any]:
    return {
        "workspace_id": str(req.workspace_id),
        "agent_id": str(req.agent_id),
        "material_id": req.material_id,
        "chunk_id": chunk.chunk_id,
        "material_version": req.version,
        "embedding_model": model,
        "text": chunk.text,
        "title": req.title,
        "category": req.category,
        "source": SOURCE,
        "has_attachment": req.attachment is not None,
        "content_hash": req.content_hash.lower(),
        "indexed_at": indexed_at,
    }


async def index_material(
    store: KnowledgeStore, embedder: GeminiEmbedder, req: IndexMaterialRequest
) -> dict[str, Any]:
    settings = get_settings()
    started = time.perf_counter()
    chunks = chunks_for(req, settings)
    content_hash = req.content_hash.lower()
    usage: list[dict[str, Any]] = []
    reused = False
    chunk_count = len(chunks)

    with observe_feature(
        settings,
        feature=FEATURE,
        prompt_version=None,
        model=embedder.model,
        workspace_id=req.workspace_id,
        agent_id=req.agent_id,
        mode=req.mode,
        contact_ref=None,
        # Só ids e contagens: o texto do material nunca vai para o Langfuse.
        trace_input={
            "material_id": req.material_id,
            "version": req.version,
            "chunks": len(chunks),
            "has_attachment": req.attachment is not None,
        },
        model_parameters={"dimensions": embedder.dimensions},
        as_type="embedding",
    ) as obs:
        indexed = await store.count_indexed(
            req.workspace_id,
            req.material_id,
            agent_id=req.agent_id,
            version=req.version,
            content_hash=content_hash,
            embedding_model=embedder.model,
        )
        # Mesma quantidade de pedaços = mesma divisão. Se o tamanho do pedaço
        # mudou (RAG_CHUNK_SIZE), a contagem difere e o material é refeito.
        if indexed > 0 and indexed == len(chunks):
            reused = True
            chunk_count = indexed
        else:
            if await store.count_newer(req.workspace_id, req.material_id, req.version) > 0:
                raise stale_version()

            if not chunks:
                await store.delete_material(req.workspace_id, req.material_id)
            else:
                embedded = await embedder.embed([c.embed_text for c in chunks])
                usage = embedded.usage
                indexed_at = datetime.now(UTC).isoformat()
                points = [
                    NewPoint(
                        id=point_id(req.workspace_id, req.agent_id, req.material_id, req.version, c.chunk_id),
                        vector=vector,
                        payload=_payload(req, c, embedder.model, indexed_at),
                    )
                    for c, vector in zip(chunks, embedded.vectors, strict=True)
                ]
                await store.upsert(req.workspace_id, points)

                # Outra versão mais nova chegou enquanto esta era gravada:
                # tira o que acabou de entrar e avisa, em vez de apagar a nova.
                if await store.count_newer(req.workspace_id, req.material_id, req.version) > 0:
                    await store.delete_material_version(req.workspace_id, req.material_id, req.version)
                    raise stale_version()

                await store.delete_material_except(
                    req.workspace_id,
                    req.material_id,
                    agent_id=req.agent_id,
                    version=req.version,
                    content_hash=content_hash,
                    embedding_model=embedder.model,
                    chunk_count=len(chunks),
                )

        obs.finish(output={"chunk_count": chunk_count, "reused": reused}, usage=usage)

    log.info(
        "ia_conhecimento_indexado",
        feature=FEATURE,
        workspace_id=req.workspace_id,
        agent_id=req.agent_id,
        material_id=req.material_id,
        version=req.version,
        chunks=chunk_count,
        reused=reused,
        calls=len(usage),
        total_tokens=sum(u["total_tokens"] for u in usage),
        ms=round((time.perf_counter() - started) * 1000),
    )
    return {
        "material_id": req.material_id,
        "version": req.version,
        "chunk_count": chunk_count,
        "reused": reused,
        "embedding_model": embedder.model,
        "usage": usage,
        "trace_id": obs.trace_id,
    }
