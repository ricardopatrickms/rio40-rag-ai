"""Busca do turno, só quando o plano pede (o cliente perguntou algo).

Sempre por semelhança (RAG): devolve os pedaços candidatos com a nota e o
vetor da consulta. Quem decide o que entra no prompt é `engine/context.py`
(nota mínima, margem, repetição, teto). Não existe mais o modo "todos os
materiais": se a busca falhar, o turno segue sem materiais e o erro fica
registrado (`error`); o agente diz que vai conferir em vez de inventar.
"""

from typing import Any

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.contracts.v1.knowledge import SearchRequest
from kontaty_ai.observability.feature_trace import observe_feature
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.rag import search as rag_search
from kontaty_ai.rag.embeddings import GeminiEmbedder, query_text
from kontaty_ai.rag.store import KnowledgeStore
from kontaty_ai.settings import get_settings

log = get_logger(__name__)

QUERY_MAX = 3_900


def build_query(messages: list[str], last_assistant: str | None, intent_name: str | None) -> str:
    parts = [*messages[-3:]]
    if last_assistant:
        parts.append(last_assistant)
    if intent_name:
        parts.append(intent_name)
    return "\n".join(p.strip() for p in parts if p and p.strip())[:QUERY_MAX] or "atendimento"


def group_materials(chunks: list[dict[str, Any]], max_chars: int | None = None) -> list[dict[str, Any]]:
    """Junta os pedaços de um mesmo material, na ordem, com o maior score."""
    by_id: dict[int, dict[str, Any]] = {}
    for c in sorted(chunks, key=lambda c: (c["material_id"], c.get("chunk_id", 0))):
        m = by_id.setdefault(
            c["material_id"],
            {
                "material_id": c["material_id"],
                "title": c.get("title") or "",
                "category": c.get("category"),
                "has_attachment": bool(c.get("has_attachment")),
                "score": c.get("score"),
                "parts": [],
            },
        )
        m["parts"].append(c.get("text") or "")
        if c.get("score") is not None and (m["score"] is None or c["score"] > m["score"]):
            m["score"] = c["score"]
    out = []
    total = 0
    ordered = (
        sorted(by_id.values(), key=lambda m: -(m["score"] or 0))
        if any(m["score"] for m in by_id.values())
        else list(by_id.values())
    )
    for m in ordered:
        text = "\n".join(m.pop("parts"))
        if max_chars is not None and total + len(text) > max_chars:
            continue
        total += len(text)
        out.append({**m, "text": text})
    return out


async def retrieve(
    store: KnowledgeStore,
    embedder: GeminiEmbedder,
    *,
    workspace_id: int,
    agent_id: int,
    mode: str,
    contact_ref: str | None,
    query: str,
    candidates: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {"chunks": [], "vector": None, "usage": [], "error": None, "query": query}
    try:
        found = await rag_search.search(
            store,
            embedder,
            SearchRequest(
                workspace_id=workspace_id,
                agent_id=agent_id,
                mode="shadow" if mode == "shadow" else "on",
                contact_ref=contact_ref,
                query=query,
                k=max(1, min(candidates, 20)),
                min_score=0.0,
            ),
        )
        out["chunks"] = found["results"]
        out["vector"] = found.get("vector")
        out["usage"] = list(found["usage"])
    except ServiceError as exc:
        out["error"] = f"rag_failed:{exc.code}"
        log.warning("ia_turno_rag_falhou", workspace_id=workspace_id, agent_id=agent_id, code=exc.code)
    return out


async def retrieve_many(
    store: KnowledgeStore,
    embedder: GeminiEmbedder,
    *,
    workspace_id: int,
    agent_id: int,
    mode: str,
    contact_ref: str | None,
    queries: list[tuple[str, str]],
    candidates: int,
) -> dict[str, Any]:
    """Várias consultas (a original, a contextualizada, as leituras alternativas)
    num só lote de embeddings; uma busca no Qdrant por consulta, sempre presa ao
    workspace e ao agente. Devolve os pedaços de cada consulta e os vetores.

    `queries`: (rótulo, texto). Nenhuma chamada ao modelo de linguagem.
    """
    out: dict[str, Any] = {"found": [], "vectors": {}, "usage": [], "error": None}
    if not queries:
        return out
    try:
        embedded = await embedder.embed([query_text(q) for _, q in queries])
        out["usage"] = list(embedded.usage)
        for (label, _), vector in zip(queries, embedded.vectors, strict=True):
            out["vectors"][label] = vector
            points = await store.search(
                workspace_id, agent_id, vector, limit=max(1, min(candidates, 20)), score_threshold=0.0
            )
            out["found"].append((label, rag_search.checked_results(points, workspace_id, agent_id)))
    except ServiceError as exc:
        out["error"] = f"rag_failed:{exc.code}"
        log.warning("ia_turno_rag_falhou", workspace_id=workspace_id, agent_id=agent_id, code=exc.code)
    return out


def observe_retrieval(turn: dict[str, Any], model: str, queries: dict[str, Any]) -> Any:
    """Etapa `agent_retrieve` no Langfuse, filha do turno: as consultas na
    entrada; na saída, candidatos com nota e o que foi enviado ao modelo."""
    return observe_feature(
        get_settings(),
        feature="agent_retrieve",
        prompt_version=None,
        model=model,
        workspace_id=int(turn["workspace_id"]),
        agent_id=int(turn["agent_id"]),
        mode="shadow" if turn.get("mode") == "shadow" else "on",
        contact_ref=turn.get("contact_ref"),
        trace_input=queries,
        model_parameters={},
        as_type="retriever",
    )
