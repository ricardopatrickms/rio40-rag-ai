"""Ambiente dos testes: segredos fixos e conhecidos, definidos antes de
qualquer import que leia a configuração."""

import os
import uuid

import pytest

os.environ.update(
    {
        "ENVIRONMENT": "test",
        "AI_SERVICE_KEYS": "k1:test-secret-0123456789",
        "AI_SCOPE_SECRET": "s" * 40,
        "LARAVEL_URL": "http://laravel.test",
        "LARAVEL_KEY_ID": "p1",
        "LARAVEL_SECRET": "internal-secret-0123456789",
        "LANGGRAPH_AES_KEY": "0123456789abcdef0123456789abcdef",
        "LANGFUSE_PUBLIC_KEY": "",
        "LANGFUSE_SECRET_KEY": "",
        "OTEL_SDK_DISABLED": "false",
        # Gemini falso: os testes trocam o transporte (tests/fake_gemini.py).
        "GEMINI_API_KEY": "test-gemini-key",
        "GEMINI_MODEL": "gemini-3.5-flash-lite",
        "GEMINI_BASE_URL": "http://gemini.test/v1beta",
        # Coleção própria de cada execução, apagada no fim (fixture abaixo):
        # os testes nunca tocam na coleção do desenvolvimento.
        "QDRANT_COLLECTION": f"test_knowledge_{uuid.uuid4().hex[:12]}",
        "EMBEDDING_MODEL": "gemini-embedding-2",
        "EMBEDDING_DIMENSIONS": "768",
    }
)
os.environ.setdefault("DATABASE_URL", "postgresql://kontaty_ai:kontaty_ai@localhost:5432/kontaty_ai")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")

from kontaty_ai.rag.store import KnowledgeStore  # noqa: E402
from kontaty_ai.settings import get_settings  # noqa: E402

get_settings.cache_clear()


@pytest.fixture(scope="session", autouse=True)
async def _apaga_a_colecao_de_teste():
    """No fim da execução, apaga a coleção criada pelos testes (se houver)."""
    yield
    s = KnowledgeStore(get_settings())
    try:
        await s.drop_collection()
    except Exception:  # noqa: S110 - Qdrant fora: não há o que apagar
        pass
    finally:
        await s.aclose()


@pytest.fixture(scope="session")
async def store():
    """KnowledgeStore na coleção da execução (criada aqui se faltar)."""
    s = KnowledgeStore(get_settings())
    await s.ensure_collection()
    yield s
    await s.aclose()


@pytest.fixture
def new_ids():
    """Ids altos e aleatórios: cada teste tem seus workspaces e agentes."""

    def make(n: int = 1) -> list[int]:
        return [900_000_000 + uuid.uuid4().int % 99_000_000 for _ in range(n)]

    return make
