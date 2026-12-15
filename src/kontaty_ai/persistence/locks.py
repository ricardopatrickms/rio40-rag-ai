"""Trava por thread no Postgres (advisory lock), seção 9.4.

A mesma chave serve ao turno (etapa 6) e à limpeza: a limpeza pula a thread
que estiver em uso, e um turno nunca roda com a limpeza mexendo na thread.
"""

from psycopg import AsyncConnection


async def try_thread_xact_lock(conn: AsyncConnection, thread_id: str) -> bool:
    """Trava até o fim da transação corrente. False = outro processo está nela."""
    cur = await conn.execute("SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0)) AS ok", (thread_id,))
    row = await cur.fetchone()
    return bool(row and row["ok"])
