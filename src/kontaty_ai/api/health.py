"""/health/live e /health/ready (seção 14.7).

Sem assinatura: o serviço só escuta em 127.0.0.1 e nenhuma das duas devolve
dado de cliente. `ready` diz se dá para atender:
- not_ready (503): Postgres ou Qdrant fora.
- degraded (200): atende, mas algo merece atenção (Langfuse desligado, limpeza
  atrasada, banco grande, coleção do RAG não pronta). Langfuse fora nunca
  tira o serviço do ar (14.8).
`checks.knowledge` mostra a coleção do RAG e o modelo de embedding (etapa 4).
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from kontaty_ai.observability import langfuse
from kontaty_ai.persistence import db
from kontaty_ai.settings import get_settings

router = APIRouter()

DB_SIZE_ALERT = 5 * 1024**3
RETENTION_ALERT = timedelta(days=2)


@router.get("/health/live")
async def live() -> dict[str, str]:
    return {"status": "live"}


@router.get("/health/ready")
async def ready(request: Request) -> JSONResponse:
    settings = get_settings()
    checks: dict[str, Any] = {}
    fatal = False
    degraded = False

    try:
        async with db.pool().connection(timeout=2) as conn:
            row = await (await conn.execute("SELECT pg_database_size(current_database()) AS s")).fetchone()
            checks["postgres"] = "ok"
            checks["db_size_bytes"] = row["s"]
            if row["s"] > DB_SIZE_ALERT:
                degraded = True
                checks["db_size"] = "acima de 5 GB"

            last = await (
                await conn.execute(
                    "SELECT started_at, finished_at, error, dry_run FROM retention_runs ORDER BY id DESC LIMIT 1"
                )
            ).fetchone()
            if last is None:
                checks["retention"] = "nunca rodou"
            else:
                checks["retention"] = {
                    "last_started_at": last["started_at"].isoformat(),
                    "dry_run": last["dry_run"],
                    "error": bool(last["error"]),
                }
                if last["started_at"] < datetime.now(UTC) - RETENTION_ALERT or last["error"]:
                    degraded = True
    except Exception as exc:
        checks["postgres"] = f"erro: {type(exc).__name__}"
        fatal = True

    try:
        http: httpx.AsyncClient = request.app.state.http
        headers = (
            {"api-key": settings.qdrant_api_key.get_secret_value()}
            if settings.qdrant_api_key.get_secret_value()
            else {}
        )
        r = await http.get(f"{settings.qdrant_url}/readyz", headers=headers, timeout=2)
        checks["qdrant"] = "ok" if r.status_code == 200 else f"http {r.status_code}"
        fatal = fatal or r.status_code != 200
    except httpx.HTTPError as exc:
        checks["qdrant"] = f"erro: {type(exc).__name__}"
        fatal = True

    # Coleção do RAG (etapa 4): sem ela só as rotas de conhecimento falham,
    # o resto atende. Se a da subida falhou, tenta criar de novo aqui.
    knowledge = await request.app.state.knowledge_store.status()
    checks["knowledge"] = {**knowledge, "embedding_model": settings.embedding_model}
    if not knowledge["ready"]:
        degraded = True

    checks["observability"] = langfuse.status(settings)
    if checks["observability"] != "enabled":
        degraded = True

    # Só a configuração: o ready não gasta chamada ao Gemini.
    checks["gemini"] = "configured" if settings.gemini_api_key.get_secret_value() else "not_configured"
    if checks["gemini"] != "configured":
        degraded = True

    status = "not_ready" if fatal else ("degraded" if degraded else "ready")
    return JSONResponse({"status": status, "checks": checks}, status_code=503 if fatal else 200)
