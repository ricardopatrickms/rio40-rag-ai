"""Checkpointer do LangGraph no Postgres, com o estado criptografado (V14).

- EncryptedSerializer (AES-EAX) com a chave de LANGGRAPH_AES_KEY.
- Desserialização restrita aos tipos seguros (allowed_msgpack_modules=None),
  para um banco comprometido não virar execução de código.
- setup() é idempotente: roda no início do processo.
"""

import os

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg_pool import AsyncConnectionPool

from kontaty_ai.settings import Settings


def make_serde(settings: Settings) -> EncryptedSerializer:
    key = settings.langgraph_aes_key.get_secret_value()
    if not key:
        raise RuntimeError(
            "LANGGRAPH_AES_KEY não configurada: o estado não pode ser gravado sem criptografia"
        )
    return EncryptedSerializer.from_pycryptodome_aes(
        serde=JsonPlusSerializer(allowed_msgpack_modules=None),
        key=key.encode(),
    )


async def make_checkpointer(pool: AsyncConnectionPool, settings: Settings) -> AsyncPostgresSaver:
    # O LangGraph também lê esta variável em alguns caminhos; manter igual.
    os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
    saver = AsyncPostgresSaver(pool, serde=make_serde(settings))  # type: ignore[arg-type]
    await saver.setup()
    return saver
