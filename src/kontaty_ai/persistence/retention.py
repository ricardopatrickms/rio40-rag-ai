"""Limpeza diária do Postgres (seção 9.5 do planejamento).

Regra que vale acima de todas: **nunca apagar o estado de uma conversa ativa.**

Na prática:
- O checkpoint aceito (`ai_threads.accepted_checkpoint_id`), seus blobs e
  seus writes nunca entram em nenhuma remoção, qualquer que seja a idade.
- Thread com turno pendente (não expirado) não é tocada.
- Thread em uso (advisory lock ocupado) é pulada nesta execução.
- Thread ativa só é apagada inteira se estiver parada há 30 dias **e** o
  Laravel confirmar que a conversa não está aberta. Sem resposta do Laravel,
  nada é apagado.
- Começa em simulação (só conta): RETENTION_APPLY=true liga a remoção.

O que é apagado:
- Ramos descartados (checkpoints fora da cadeia aceita) com mais de 24 h.
- Histórico aceito além dos últimos 10 turnos.
- Writes de passos intermediários com mais de 24 h (menos os do aceito).
- Blobs que nenhum checkpoint restante referencia.
- Thread encerrada: fica só o checkpoint aceito por 30 dias; depois, tudo.
- ai_turn_requests com mais de 7 dias; retention_runs com mais de 90.

Rodar:  python -m kontaty_ai.persistence.retention            (simulação)
        RETENTION_APPLY=true python -m kontaty_ai.persistence.retention
"""

import asyncio
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

import orjson
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from kontaty_ai.observability.logging import configure, get_logger
from kontaty_ai.persistence.locks import try_thread_xact_lock
from kontaty_ai.settings import Settings, get_settings
from kontaty_ai.tools.laravel import LaravelClient, LaravelError

log = get_logger(__name__)

DISCARDED_TTL = timedelta(hours=24)
WRITES_TTL = timedelta(hours=24)
KEEP_ACCEPTED_TURNS = 10
CLOSED_TTL = timedelta(days=30)
IDLE_TTL = timedelta(days=30)
PENDING_EXPIRY = timedelta(minutes=10)
TURN_REQUESTS_TTL = timedelta(days=7)
RUNS_TTL = timedelta(days=90)
MAX_CHAIN = 2000


class Retention:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        settings: Settings,
        laravel: LaravelClient,
        now: datetime | None = None,
    ) -> None:
        self.pool = pool
        self.settings = settings
        self.laravel = laravel
        self.now = now or datetime.now(UTC)
        self.apply = settings.retention_apply
        self.counts: Counter[str] = Counter()

    # ------------------------------------------------------------------ run

    async def run(self) -> dict[str, Any]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                "INSERT INTO retention_runs (dry_run) VALUES (%s) RETURNING id", (not self.apply,)
            )
            run_id = (await cur.fetchone())["id"]

        error = None
        try:
            await self._closed_threads()
            await self._idle_active_threads()
            await self._prune_active_threads()
            await self._sensitive_threads()
            await self._batched_delete(
                "ai_turn_requests", "created_at < %s", self.now - TURN_REQUESTS_TTL, "turn_requests"
            )
            await self._batched_delete(
                "retention_runs", "started_at < %s", self.now - RUNS_TTL, "retention_runs"
            )
        except Exception as exc:  # registra e sobe: a execução fica marcada com erro
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            async with self.pool.connection() as conn:
                size = await (
                    await conn.execute("SELECT pg_database_size(current_database()) AS s")
                ).fetchone()
                await conn.execute(
                    "UPDATE retention_runs SET finished_at = now(), counts = %s, db_size_bytes = %s, error = %s"
                    " WHERE id = %s",
                    (orjson.dumps(dict(self.counts)).decode(), size["s"], error, run_id),
                )
            log.info("limpeza_concluida", apply=self.apply, counts=dict(self.counts), error=error)

        return {"run_id": run_id, "apply": self.apply, "counts": dict(self.counts)}

    # ------------------------------------------------------- tipos de thread

    async def _closed_threads(self) -> None:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT thread_id, accepted_checkpoint_id, closed_at FROM ai_threads"
                    " WHERE status = 'closed' AND pending_turn_id IS NULL ORDER BY closed_at LIMIT %s",
                    (self.settings.retention_threads_per_run,),
                )
            ).fetchall()

        for row in rows:
            if row["closed_at"] and row["closed_at"] < self.now - CLOSED_TTL:
                await self._delete_thread(row["thread_id"], "encerrada_apagada")
            else:
                # Encerrada há pouco: fica só o aceito, para retomar se reabrir.
                await self._prune_thread(row["thread_id"], row["accepted_checkpoint_id"], keep_turns=1)

    async def _idle_active_threads(self) -> None:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT thread_id, workspace_id, contact_id FROM ai_threads"
                    " WHERE status = 'active' AND last_activity_at < %s"
                    " AND (pending_turn_id IS NULL OR pending_since < %s)"
                    " ORDER BY last_activity_at LIMIT %s",
                    (self.now - IDLE_TTL, self.now - PENDING_EXPIRY, self.settings.retention_threads_per_run),
                )
            ).fetchall()

        if not rows:
            return

        candidates = [r for r in rows if r["contact_id"] is not None]
        self.counts["parada_sem_contato_mantida"] += len(rows) - len(candidates)
        if not candidates:
            return

        try:
            status = await self.laravel.thread_status(
                [
                    {
                        "thread_id": r["thread_id"],
                        "workspace_id": r["workspace_id"],
                        "contact_id": r["contact_id"],
                    }
                    for r in candidates
                ]
            )
        except LaravelError as exc:
            # Sem confirmação do Laravel, nenhuma thread ativa é apagada.
            self.counts["parada_sem_resposta_do_laravel"] += len(candidates)
            log.warning("limpeza_laravel_sem_resposta", error=str(exc), threads=len(candidates))
            return

        for r in candidates:
            item = status.get(r["thread_id"])
            if item is None or item.get("open", True):
                # Ausente da resposta conta como aberta: na dúvida, mantém.
                self.counts["parada_mas_aberta_mantida"] += 1
                continue
            await self._delete_thread(r["thread_id"], "parada_apagada")

    async def _prune_active_threads(self) -> None:
        async with self.pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT thread_id, accepted_checkpoint_id FROM ai_threads"
                    " WHERE status = 'active' AND (pending_turn_id IS NULL OR pending_since < %s)"
                    " ORDER BY last_activity_at LIMIT %s",
                    (self.now - PENDING_EXPIRY, self.settings.retention_threads_per_run),
                )
            ).fetchall()
            self.counts["pendente_nao_tocada"] += (
                await (
                    await conn.execute(
                        "SELECT count(*) AS n FROM ai_threads WHERE pending_turn_id IS NOT NULL"
                        " AND pending_since >= %s",
                        (self.now - PENDING_EXPIRY,),
                    )
                ).fetchone()
            )["n"]

        for row in rows:
            await self._prune_thread(row["thread_id"], row["accepted_checkpoint_id"], KEEP_ACCEPTED_TURNS)

    async def _sensitive_threads(self) -> None:
        # Teto de 30 dias para valor sensível numa thread ativa: apaga só os
        # valores, mantendo o status de cada campo. Depende do esquema de
        # estado do motor (etapa 6); até lá, só conta.
        async with self.pool.connection() as conn:
            row = await (
                await conn.execute(
                    "SELECT count(*) AS n FROM ai_threads WHERE status = 'active' AND has_sensitive"
                    " AND last_activity_at < %s",
                    (self.now - IDLE_TTL,),
                )
            ).fetchone()
        self.counts["sensivel_vencido_aguardando_etapa_6"] += row["n"]

    # --------------------------------------------------------- operações

    async def _delete_thread(self, thread_id: str, label: str) -> None:
        async with self.pool.connection() as conn, conn.transaction():
            if not await try_thread_xact_lock(conn, thread_id):
                self.counts["em_uso_pulada"] += 1
                return
            n = await self._count(
                conn, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", (thread_id,)
            )
            self.counts[label] += 1
            self.counts["checkpoints"] += n
            if self.apply:
                # Mesmo efeito do adelete_thread do checkpointer (V14), dentro
                # da transação que segura a trava e apaga o registro da thread.
                for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                    await conn.execute(f"DELETE FROM {table} WHERE thread_id = %s", (thread_id,))  # noqa: S608
                await conn.execute("DELETE FROM ai_threads WHERE thread_id = %s", (thread_id,))

    async def _prune_thread(self, thread_id: str, accepted: str | None, keep_turns: int) -> None:
        cutoff = self.now - DISCARDED_TTL
        async with self.pool.connection() as conn, conn.transaction():
            if not await try_thread_xact_lock(conn, thread_id):
                self.counts["em_uso_pulada"] += 1
                return

            keep = await self._accepted_chain(conn, thread_id, accepted, keep_turns)
            if accepted and accepted not in keep:
                # O ponteiro aponta para um checkpoint que não existe (banco
                # restaurado, perda): não mexe; o turno seguinte reidrata.
                self.counts["aceito_ausente_nao_tocada"] += 1
                return

            # Checkpoints fora da cadeia mantida e com mais de 24 h.
            doomed = [
                r["checkpoint_id"]
                for r in await (
                    await conn.execute(
                        "SELECT checkpoint_id FROM checkpoints WHERE thread_id = %s AND checkpoint_ns = ''"
                        " AND (checkpoint->>'ts')::timestamptz < %s AND NOT (checkpoint_id = ANY(%s::text[]))",
                        (thread_id, cutoff, list(keep)),
                    )
                ).fetchall()
            ]

            # Writes: de checkpoint apagado, ou de passo com mais de 24 h; os
            # do aceito nunca.
            writes_where = (
                "thread_id = %s AND checkpoint_ns = '' AND checkpoint_id IS DISTINCT FROM %s::text"
                " AND (checkpoint_id = ANY(%s::text[]) OR checkpoint_id IN ("
                "   SELECT checkpoint_id FROM checkpoints WHERE thread_id = %s AND checkpoint_ns = ''"
                "   AND (checkpoint->>'ts')::timestamptz < %s))"
            )
            writes_args = (thread_id, accepted, doomed, thread_id, cutoff)

            # Blobs que nenhum checkpoint restante referencia.
            blobs_where = (
                "b.thread_id = %s AND b.checkpoint_ns = '' AND NOT EXISTS ("
                "  SELECT 1 FROM checkpoints c WHERE c.thread_id = b.thread_id"
                "  AND c.checkpoint_ns = b.checkpoint_ns AND NOT (c.checkpoint_id = ANY(%s::text[]))"
                "  AND c.checkpoint -> 'channel_versions' ->> b.channel = b.version)"
            )
            blobs_args = (thread_id, doomed)

            self.counts["checkpoints"] += len(doomed)
            self.counts["writes"] += await self._count(
                conn,
                f"SELECT count(*) AS n FROM checkpoint_writes WHERE {writes_where}",
                writes_args,  # noqa: S608
            )
            self.counts["blobs"] += await self._count(
                conn,
                f"SELECT count(*) AS n FROM checkpoint_blobs b WHERE {blobs_where}",
                blobs_args,  # noqa: S608
            )

            if self.apply:
                await conn.execute(f"DELETE FROM checkpoint_writes WHERE {writes_where}", writes_args)  # noqa: S608
                if doomed:
                    await conn.execute(
                        "DELETE FROM checkpoints WHERE thread_id = %s AND checkpoint_ns = ''"
                        " AND checkpoint_id = ANY(%s::text[])",
                        (thread_id, doomed),
                    )
                await conn.execute(f"DELETE FROM checkpoint_blobs b WHERE {blobs_where}", blobs_args)  # noqa: S608

    async def _accepted_chain(
        self, conn: AsyncConnection, thread_id: str, accepted: str | None, keep_turns: int
    ) -> set[str]:
        """O aceito e seus ancestrais até `keep_turns` turnos (cada turno começa
        num checkpoint de origem 'input')."""
        if not accepted:
            return set()
        rows = await (
            await conn.execute(
                """
                WITH RECURSIVE chain AS (
                    SELECT checkpoint_id, parent_checkpoint_id, metadata->>'source' AS source, 1 AS depth
                    FROM checkpoints WHERE thread_id = %s AND checkpoint_ns = '' AND checkpoint_id = %s
                  UNION ALL
                    SELECT c.checkpoint_id, c.parent_checkpoint_id, c.metadata->>'source', chain.depth + 1
                    FROM checkpoints c JOIN chain ON c.checkpoint_id = chain.parent_checkpoint_id
                    WHERE c.thread_id = %s AND c.checkpoint_ns = '' AND chain.depth < %s
                )
                SELECT checkpoint_id, source FROM chain ORDER BY depth
                """,
                (thread_id, accepted, thread_id, MAX_CHAIN),
            )
        ).fetchall()

        keep: set[str] = set()
        turns = 0
        for row in rows:
            keep.add(row["checkpoint_id"])
            if row["source"] == "input":
                turns += 1
                if turns >= keep_turns:
                    break
        return keep

    async def _batched_delete(self, table: str, where: str, arg: Any, label: str) -> None:
        async with self.pool.connection() as conn:
            n = await self._count(conn, f"SELECT count(*) AS n FROM {table} WHERE {where}", (arg,))  # noqa: S608
            self.counts[label] += n
            if not self.apply:
                return
            while True:
                cur = await conn.execute(
                    f"DELETE FROM {table} WHERE ctid IN (SELECT ctid FROM {table} WHERE {where} LIMIT %s)",  # noqa: S608
                    (arg, self.settings.retention_batch),
                )
                if cur.rowcount < self.settings.retention_batch:
                    break

    @staticmethod
    async def _count(conn: AsyncConnection, sql: str, args: tuple[Any, ...]) -> int:
        row = await (await conn.execute(sql, args)).fetchone()
        return int(row["n"])


def seconds_until_next(hour: int, minute: int, now: datetime | None = None) -> float:
    """Segundos até a próxima HH:MM no horário de Brasília (a limpeza é de madrugada)."""
    from zoneinfo import ZoneInfo

    tz = ZoneInfo("America/Sao_Paulo")
    current = (now or datetime.now(UTC)).astimezone(tz)
    target = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= current:
        target += timedelta(days=1)
    return (target - current).total_seconds()


async def _once(settings: Settings) -> None:
    from kontaty_ai.persistence.db import make_pool

    pool = make_pool(settings)
    await pool.open()
    laravel = LaravelClient(settings)
    try:
        result = await Retention(pool, settings, laravel).run()
        print(orjson.dumps(result).decode())  # noqa: T201
    finally:
        await laravel.aclose()
        await pool.close()


async def _main(loop: bool) -> None:
    settings = get_settings()
    configure()
    if not loop:
        await _once(settings)
        return
    # Container `retention`: uma vez por dia às 03:30. Um erro numa noite não
    # derruba o laço; fica em retention_runs e o /health/ready mostra.
    while True:
        await asyncio.sleep(seconds_until_next(3, 30))
        try:
            await _once(settings)
        except Exception as exc:
            log.error("limpeza_falhou", error_type=type(exc).__name__)


if __name__ == "__main__":
    import sys

    asyncio.run(_main(loop="--loop" in sys.argv))
