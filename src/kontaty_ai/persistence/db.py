"""Pool de conexões do Postgres.

Configuração exigida pelo checkpointer do LangGraph (V14): autocommit, linhas
como dict e sem prepared statements (prepare_threshold=0).
"""

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from kontaty_ai.settings import Settings

_pool: AsyncConnectionPool | None = None


def make_pool(settings: Settings) -> AsyncConnectionPool:
    return AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=settings.db_pool_max,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )


async def open_pool(settings: Settings) -> AsyncConnectionPool:
    global _pool
    _pool = make_pool(settings)
    await _pool.open(wait=False)
    return _pool


def pool() -> AsyncConnectionPool:
    if _pool is None:
        raise RuntimeError("pool do Postgres não iniciado")
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
