"""Alembic: só as tabelas próprias. As do checkpointer (checkpoints,
checkpoint_blobs, checkpoint_writes, checkpoint_migrations) são do LangGraph e
criadas pelo setup() dele."""

from alembic import context
from sqlalchemy import create_engine

from kontaty_ai.settings import get_settings


def _url() -> str:
    url = get_settings().database_url
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def run_migrations_online() -> None:
    engine = create_engine(_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=None, version_table="alembic_version")
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    context.configure(url=_url(), literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    run_migrations_online()
