"""Dependências das rotas /v1."""

from fastapi import Request

from kontaty_ai.llm.gemini import GeminiClient
from kontaty_ai.rag.embeddings import GeminiEmbedder
from kontaty_ai.rag.store import KnowledgeStore


def get_llm(request: Request) -> GeminiClient:
    """Cliente do Gemini criado na subida (main.lifespan); os testes trocam por um falso."""
    return request.app.state.gemini


def get_embedder(request: Request) -> GeminiEmbedder:
    """Embeddings do Gemini, criado na subida; os testes trocam o transporte."""
    return request.app.state.embedder


def get_store(request: Request) -> KnowledgeStore:
    """Porta única para o Qdrant, criada na subida."""
    return request.app.state.knowledge_store
