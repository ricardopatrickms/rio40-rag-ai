"""Estado do assistente entre as rodadas de function calling (etapa 7, §6).

Guarda, por `turn_id`, as `contents` da conversa com o modelo (com as partes
do modelo exatamente como o Gemini devolveu, inclusive as assinaturas de
pensamento que ele exige de volta), as chamadas pendentes e o que é preciso
para montar a próxima rodada. Tudo cifrado com a mesma chave e o mesmo
EncryptedSerializer do checkpointer (LANGGRAPH_AES_KEY): o conteúdo é JSON
serializado com orjson e cifrado como bytes, então volta byte por byte.

Validade de 15 minutos a partir da última gravação. A leitura ignora o que
venceu e cada gravação apaga as linhas vencidas, então a tabela não cresce
sem a limpeza diária.
"""

from datetime import timedelta
from typing import Any

import orjson
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from psycopg_pool import AsyncConnectionPool

TTL = timedelta(minutes=15)


class AssistantTurnStore:
    def __init__(self, pool: AsyncConnectionPool, serde: EncryptedSerializer) -> None:
        self.pool = pool
        self.serde = serde

    def _seal(self, state: dict[str, Any]) -> tuple[str, bytes]:
        return self.serde.dumps_typed(orjson.dumps(state))

    def _open(self, kind: str, blob: bytes) -> dict[str, Any]:
        raw = self.serde.loads_typed((kind, bytes(blob)))
        state = orjson.loads(raw)
        if not isinstance(state, dict):
            raise ValueError("estado do assistente corrompido")
        return state

    async def save(self, turn_id: str, workspace_id: int, round_no: int, state: dict[str, Any]) -> None:
        """Grava (ou substitui) o estado do turno e apaga os vencidos."""
        kind, blob = self._seal(state)
        async with self.pool.connection() as conn:
            await conn.execute("DELETE FROM ai_assistant_turns WHERE expires_at < now()")
            await conn.execute(
                """
                INSERT INTO ai_assistant_turns (turn_id, workspace_id, round, state_type, state, expires_at)
                VALUES (%s, %s, %s, %s, %s, now() + %s)
                ON CONFLICT (turn_id) DO UPDATE SET
                    workspace_id = EXCLUDED.workspace_id,
                    round = EXCLUDED.round,
                    state_type = EXCLUDED.state_type,
                    state = EXCLUDED.state,
                    expires_at = EXCLUDED.expires_at,
                    updated_at = now()
                """,
                (turn_id, workspace_id, round_no, kind, blob, TTL),
            )

    async def load(self, turn_id: str) -> tuple[int, dict[str, Any]] | None:
        """(rodada, estado) do turno; None se não existe ou venceu."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "SELECT round, state_type, state FROM ai_assistant_turns WHERE turn_id = %s AND expires_at > now()",
                (turn_id,),
            )
            row = await cur.fetchone()
        if row is None:
            return None
        return int(row["round"]), self._open(row["state_type"], row["state"])

    async def advance(self, turn_id: str, expected_round: int, state: dict[str, Any]) -> bool:
        """Próxima rodada, só se ninguém avançou o turno no meio (rodada igual à lida)."""
        kind, blob = self._seal(state)
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE ai_assistant_turns
                   SET round = round + 1, state_type = %s, state = %s,
                       expires_at = now() + %s, updated_at = now()
                 WHERE turn_id = %s AND round = %s AND expires_at > now()
                """,
                (kind, blob, TTL, turn_id, expected_round),
            )
            return cur.rowcount == 1

    async def finish(self, turn_id: str, expected_round: int) -> bool:
        """Turno respondido: o estado sai da tabela."""
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "DELETE FROM ai_assistant_turns WHERE turn_id = %s AND round = %s AND expires_at > now()",
                (turn_id, expected_round),
            )
            return cur.rowcount == 1
