"""Busca nos materiais do agente (POST /v1/knowledge/search, feature `rag`).

- um embedding da consulta, com o prefixo de consulta;
- busca com filtro obrigatório de workspace e agente (store.py);
- conferência depois da busca: todo ponto devolvido tem o payload comparado
  de novo com o workspace e o agente pedidos. Divergência descarta o ponto e
  registra `rag_isolation_violation` (sem o texto).

No Langfuse: a consulta vai mascarada; os resultados só como ids e scores.
"""

import time
from typing import Any

from kontaty_ai.contracts.v1.knowledge import SearchRequest
from kontaty_ai.observability.feature_trace import observe_feature
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.rag.embeddings import GeminiEmbedder, query_text
from kontaty_ai.rag.store import KnowledgeStore
from kontaty_ai.settings import get_settings

log = get_logger(__name__)

FEATURE = "rag"


def _ms(since: float) -> int:
    return round((time.perf_counter() - since) * 1000)


def checked_results(points: list[Any], workspace_id: int, agent_id: int) -> list[dict[str, Any]]:
    """Confere de novo o dono de cada ponto e monta a resposta, do maior score para o menor."""
    results = []
    for p in points:
        payload = p.payload or {}
        if payload.get("workspace_id") != str(workspace_id) or payload.get("agent_id") != str(agent_id):
            # Nunca deveria acontecer (o filtro vai na busca). Só ids no log.
            log.error(
                "rag_isolation_violation",
                workspace_id=workspace_id,
                agent_id=agent_id,
                point_id=str(p.id),
                point_workspace_id=str(payload.get("workspace_id")),
                point_agent_id=str(payload.get("agent_id")),
                material_id=payload.get("material_id"),
            )
            continue
        results.append(
            {
                "material_id": int(payload.get("material_id", 0)),
                "chunk_id": int(payload.get("chunk_id", 0)),
                "material_version": int(payload.get("material_version", 0)),
                "score": float(getattr(p, "score", 0.0) or 0.0),
                "title": str(payload.get("title") or ""),
                "category": payload.get("category"),
                "text": str(payload.get("text") or ""),
                "has_attachment": bool(payload.get("has_attachment")),
            }
        )
    results.sort(key=lambda r: r["score"], reverse=True)
    return results


async def search(store: KnowledgeStore, embedder: GeminiEmbedder, req: SearchRequest) -> dict[str, Any]:
    settings = get_settings()
    with observe_feature(
        settings,
        feature=FEATURE,
        prompt_version=None,
        model=embedder.model,
        workspace_id=req.workspace_id,
        agent_id=req.agent_id,
        mode=req.mode,
        contact_ref=req.contact_ref,
        # A consulta passa pela máscara do SDK (masking.py).
        trace_input={"query": req.query, "k": req.k, "min_score": req.min_score},
        model_parameters={"dimensions": embedder.dimensions},
        as_type="embedding",
    ) as obs:
        started = time.perf_counter()
        embedded = await embedder.embed([query_text(req.query)])
        embed_ms = _ms(started)

        started = time.perf_counter()
        points = await store.search(
            req.workspace_id, req.agent_id, embedded.vectors[0], limit=req.k, score_threshold=req.min_score
        )
        search_ms = _ms(started)

        results = checked_results(points, req.workspace_id, req.agent_id)
        obs.finish(
            output={
                "results": [
                    {
                        "material_id": r["material_id"],
                        "chunk_id": r["chunk_id"],
                        "score": round(r["score"], 4),
                    }
                    for r in results
                ],
                "timings_ms": {"embed": embed_ms, "search": search_ms},
            },
            usage=embedded.usage,
        )

    log.info(
        "ia_conhecimento_busca",
        feature=FEATURE,
        workspace_id=req.workspace_id,
        agent_id=req.agent_id,
        mode=req.mode,
        k=req.k,
        results=len(results),
        discarded=len(points) - len(results),
        top_score=round(results[0]["score"], 4) if results else None,
        total_tokens=sum(u["total_tokens"] for u in embedded.usage),
        embed_ms=embed_ms,
        search_ms=search_ms,
    )
    return {
        "results": results,
        # Para o motor comparar a consulta com as orientações do roteiro sem gerar outro embedding.
        "vector": embedded.vectors[0],
        "embedding_model": embedder.model,
        "usage": embedded.usage,
        "timings_ms": {"embed": embed_ms, "search": search_ms},
        "trace_id": obs.trace_id,
    }
