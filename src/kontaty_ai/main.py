"""Aplicação FastAPI.

Ordem de subida: logs -> Langfuse (nunca impede a subida) -> Postgres ->
checkpointer (setup idempotente) -> clientes HTTP (Laravel, Gemini e embeddings)
-> coleção do Qdrant (idempotente; falha não impede a subida, o /health/ready
mostra e a primeira operação tenta de novo). Na descida, o Langfuse
tem 5 s para esvaziar a fila e o resto fecha em seguida.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI

from kontaty_ai.api import errors, health
from kontaty_ai.api.security import require_signature
from kontaty_ai.api.v1 import (
    agent_turns,
    assistant,
    context_blocks,
    copilot,
    flows,
    knowledge,
    media,
    ping,
    registrations,
    reservations,
    reviews,
    summaries,
    training,
)
from kontaty_ai.llm.gemini import GeminiClient
from kontaty_ai.observability import langfuse
from kontaty_ai.observability.logging import configure, get_logger
from kontaty_ai.persistence import db
from kontaty_ai.persistence.checkpointer import make_checkpointer
from kontaty_ai.rag.embeddings import GeminiEmbedder
from kontaty_ai.rag.store import KnowledgeStore
from kontaty_ai.settings import get_settings
from kontaty_ai.tools.laravel import LaravelClient

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure()
    try:
        langfuse.init(settings)
    except Exception as exc:  # observação nunca impede o atendimento (14.8)
        log.warning("langfuse_indisponivel", error_type=type(exc).__name__)

    pool = await db.open_pool(settings)
    app.state.checkpointer = None
    try:
        app.state.checkpointer = await make_checkpointer(pool, settings)
    except Exception as exc:
        # Sem checkpointer o serviço sobe e o /health/ready mostra o motivo;
        # nenhuma rota da etapa 1 depende dele.
        log.error("checkpointer_indisponivel", error_type=type(exc).__name__)

    app.state.http = httpx.AsyncClient()
    app.state.laravel = LaravelClient(settings)
    app.state.gemini = GeminiClient(settings)
    app.state.embedder = GeminiEmbedder(settings)
    app.state.knowledge_store = KnowledgeStore(settings)
    try:
        await app.state.knowledge_store.ensure_collection()
    except Exception as exc:
        log.error("colecao_do_qdrant_indisponivel", error_type=type(exc).__name__)
    log.info("servico_iniciado", environment=settings.environment)
    try:
        yield
    finally:
        langfuse.shutdown(timeout=5)
        await app.state.laravel.aclose()
        await app.state.gemini.aclose()
        await app.state.embedder.aclose()
        await app.state.knowledge_store.aclose()
        await app.state.http.aclose()
        await db.close_pool()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Kontaty AI",
        version="0.1.0",
        lifespan=lifespan,
        # Contrato com o Laravel: /openapi.json fica disponível só na rede local.
        docs_url=None,
        redoc_url=None,
    )
    errors.install(app)
    app.include_router(health.router)
    signed = [Depends(require_signature)]
    app.include_router(ping.router, prefix="/v1", dependencies=signed)
    for router in (media.router, summaries.router, flows.router, knowledge.router, agent_turns.router):
        app.include_router(router, prefix="/v1", dependencies=signed)
    # Etapa 7: copiloto, revisão, treino e assistente.
    for router in (
        copilot.router,
        reviews.router,
        training.router,
        assistant.router,
        context_blocks.router,
        reservations.router,
        registrations.router,
    ):
        app.include_router(router, prefix="/v1", dependencies=signed)
    return app


app = create_app()
