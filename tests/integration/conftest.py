"""Integração com Postgres e Qdrant de verdade (docker compose run --rm test).

O banco é o `postgres-test` (tmpfs): as migrações e o setup do checkpointer
rodam uma vez por sessão, e a fixture `db` esvazia as tabelas antes de cada
teste que a usa.
"""

import pytest
from alembic import command
from alembic.config import Config

from kontaty_ai.persistence.checkpointer import make_checkpointer
from kontaty_ai.persistence.db import make_pool
from kontaty_ai.settings import get_settings

TABLES = "checkpoint_writes, checkpoint_blobs, checkpoints, ai_threads, ai_turn_requests, retention_runs"


@pytest.fixture(scope="session")
async def pool():
    command.upgrade(Config("alembic.ini"), "head")
    p = make_pool(get_settings())
    await p.open()
    yield p
    await p.close()


@pytest.fixture(scope="session")
async def saver(pool):
    return await make_checkpointer(pool, get_settings())


@pytest.fixture
async def db(pool, saver):
    async with pool.connection() as conn:
        await conn.execute(f"TRUNCATE {TABLES}")  # noqa: S608
    return pool
