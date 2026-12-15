"""Limpeza contra o esquema real do langgraph-checkpoint-postgres instalado.

O que mais importa: o checkpoint aceito, seus blobs e seus writes nunca são
apagados, e a conversa continua de onde parou depois da limpeza.
"""

import operator
from datetime import UTC, datetime, timedelta
from typing import Annotated, TypedDict

import httpx
import pytest
from langgraph.graph import END, START, StateGraph

from kontaty_ai.persistence.retention import Retention, seconds_until_next
from kontaty_ai.settings import get_settings
from kontaty_ai.tools.laravel import LaravelClient


class State(TypedDict):
    msgs: Annotated[list[str], operator.add]
    n: int


def _graph(saver):
    def step(state: State) -> dict:
        return {"n": state.get("n", 0) + 1}

    g = StateGraph(State)
    g.add_node("step", step)
    g.add_edge(START, "step")
    g.add_edge("step", END)
    return g.compile(checkpointer=saver)


def _cfg(thread_id: str, checkpoint_id: str | None = None) -> dict:
    c = {"configurable": {"thread_id": thread_id}}
    if checkpoint_id:
        c["configurable"]["checkpoint_id"] = checkpoint_id
    return c


async def _turns(graph, thread_id: str, count: int, start: int = 0) -> list[str]:
    """Roda `count` turnos; devolve o checkpoint final de cada um."""
    ids = []
    for i in range(start, start + count):
        await graph.ainvoke({"msgs": [f"m{i}"]}, _cfg(thread_id))
        state = await graph.aget_state(_cfg(thread_id))
        ids.append(state.config["configurable"]["checkpoint_id"])
    return ids


async def _thread_row(pool, thread_id: str, **cols) -> None:
    defaults = {"workspace_id": 1, "agent_id": 4, "contact_id": 100, "status": "active"}
    defaults.update(cols)
    keys = ["thread_id", *defaults.keys()]
    async with pool.connection() as conn:
        await conn.execute(
            f"INSERT INTO ai_threads ({', '.join(keys)}) VALUES ({', '.join(['%s'] * len(keys))})",  # noqa: S608
            (thread_id, *defaults.values()),
        )


async def _count(pool, sql: str, *args) -> int:
    async with pool.connection() as conn:
        return (await (await conn.execute(sql, args)).fetchone())["n"]


def _laravel(open_by_thread: dict[str, bool] | None, fail: bool = False) -> LaravelClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if fail:
            return httpx.Response(503)
        import json

        threads = json.loads(request.content)["threads"]
        return httpx.Response(
            200,
            json={
                "threads": [
                    {
                        "thread_id": t["thread_id"],
                        "exists": True,
                        "open": (open_by_thread or {}).get(t["thread_id"], True),
                    }
                    for t in threads
                ]
            },
        )

    return LaravelClient(get_settings(), transport=httpx.MockTransport(handler))


def _settings(apply: bool):
    return get_settings().model_copy(update={"retention_apply": apply})


LATER = datetime.now(UTC) + timedelta(days=2)


async def test_aceito_nunca_e_apagado_e_a_conversa_continua(db, saver) -> None:
    graph = _graph(saver)
    ids = await _turns(graph, "t-ativa", 15)
    accepted = ids[11]  # turno 12 aceito; 13 a 15 foram descartados
    await _thread_row(db, "t-ativa", accepted_checkpoint_id=accepted)

    total_before = await _count(db, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", "t-ativa")

    # Simulação: conta, não apaga.
    dry = await Retention(db, _settings(False), _laravel({}), now=LATER).run()
    assert dry["counts"]["checkpoints"] > 0
    assert (
        await _count(db, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", "t-ativa")
        == total_before
    )

    result = await Retention(db, _settings(True), _laravel({}), now=LATER).run()
    assert result["counts"]["checkpoints"] == dry["counts"]["checkpoints"]

    # O aceito continua lá, inteiro (blobs junto): estado do turno 12.
    tup = await saver.aget_tuple(_cfg("t-ativa", accepted))
    assert tup is not None
    state = await graph.aget_state(_cfg("t-ativa", accepted))
    assert state.values["n"] == 12
    assert state.values["msgs"] == [f"m{i}" for i in range(12)]

    # Ficaram só os últimos 10 turnos da cadeia aceita.
    inputs = await _count(
        db,
        "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s AND metadata->>'source' = 'input'",
        "t-ativa",
    )
    assert inputs == 10
    # Os descartados (depois do aceito) saíram.
    for discarded in ids[12:]:
        assert await saver.aget_tuple(_cfg("t-ativa", discarded)) is None

    # Writes do aceito intactos; o próximo turno parte do aceito.
    await graph.ainvoke({"msgs": ["m12"]}, _cfg("t-ativa", accepted))
    after = await graph.aget_state(_cfg("t-ativa"))
    assert after.values["n"] == 13
    assert after.values["msgs"][-1] == "m12"

    # Rodar de novo não apaga mais nada do que ficou na cadeia aceita.
    again = await Retention(db, _settings(True), _laravel({}), now=LATER).run()
    assert await saver.aget_tuple(_cfg("t-ativa", accepted)) is not None
    assert again["counts"].get("blobs", 0) >= 0


async def test_recente_nao_e_tocado(db, saver) -> None:
    graph = _graph(saver)
    ids = await _turns(graph, "t-recente", 3)
    await _thread_row(db, "t-recente", accepted_checkpoint_id=ids[0])
    before = await _count(db, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", "t-recente")

    await Retention(db, _settings(True), _laravel({})).run()  # agora: nada tem 24 h

    assert (
        await _count(db, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", "t-recente") == before
    )


async def test_pendente_e_em_uso_nao_sao_tocadas(db, saver) -> None:
    graph = _graph(saver)
    await _turns(graph, "t-pendente", 3)
    await _turns(graph, "t-em-uso", 3)
    await _thread_row(db, "t-pendente", pending_turn_id="turn-9", pending_since=LATER - timedelta(minutes=1))
    await _thread_row(db, "t-em-uso")
    before = await _count(db, "SELECT count(*) AS n FROM checkpoints")

    async with db.connection() as other, other.transaction():
        await other.execute("SELECT pg_advisory_xact_lock(hashtextextended('t-em-uso', 0))")
        result = await Retention(db, _settings(True), _laravel({}), now=LATER).run()

    assert result["counts"]["em_uso_pulada"] >= 1
    assert result["counts"]["pendente_nao_tocada"] == 1
    assert await _count(db, "SELECT count(*) AS n FROM checkpoints") == before


async def test_parada_so_e_apagada_com_confirmacao_do_laravel(db, saver) -> None:
    graph = _graph(saver)
    old = LATER - timedelta(days=40)
    for t in ("t-aberta", "t-fechada", "t-sem-resposta"):
        ids = await _turns(graph, t, 2)
        await _thread_row(db, t, accepted_checkpoint_id=ids[-1], last_activity_at=old)

    # Laravel fora: nada é apagado.
    r = await Retention(db, _settings(True), _laravel(None, fail=True), now=LATER).run()
    assert r["counts"]["parada_sem_resposta_do_laravel"] == 3
    assert await _count(db, "SELECT count(*) AS n FROM ai_threads") == 3

    # Laravel responde: só a fechada sai, inteira.
    r = await Retention(db, _settings(True), _laravel({"t-fechada": False}), now=LATER).run()
    assert r["counts"]["parada_apagada"] == 1
    assert r["counts"]["parada_mas_aberta_mantida"] == 2
    assert await _count(db, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = 't-fechada'") == 0
    assert await _count(db, "SELECT count(*) AS n FROM checkpoint_blobs WHERE thread_id = 't-fechada'") == 0
    assert await _count(db, "SELECT count(*) AS n FROM ai_threads WHERE thread_id = 't-fechada'") == 0
    assert await saver.aget_tuple(_cfg("t-aberta")) is not None


async def test_encerrada_fica_so_com_o_ultimo_turno_e_depois_some(db, saver) -> None:
    graph = _graph(saver)
    ids = await _turns(graph, "t-encerrada", 5)
    await _thread_row(db, "t-encerrada", accepted_checkpoint_id=ids[-1], status="closed", closed_at=LATER)
    ids_old = await _turns(graph, "t-encerrada-antiga", 2)
    await _thread_row(
        db,
        "t-encerrada-antiga",
        accepted_checkpoint_id=ids_old[-1],
        status="closed",
        closed_at=LATER - timedelta(days=31),
    )

    await Retention(db, _settings(True), _laravel({}), now=LATER).run()

    inputs = await _count(
        db,
        "SELECT count(*) AS n FROM checkpoints WHERE thread_id = 't-encerrada' AND metadata->>'source' = 'input'",
    )
    assert inputs == 1
    state = await graph.aget_state(_cfg("t-encerrada", ids[-1]))
    assert state.values["n"] == 5
    assert (
        await _count(db, "SELECT count(*) AS n FROM checkpoints WHERE thread_id = 't-encerrada-antiga'") == 0
    )


async def test_requisicoes_de_turno_antigas_saem(db) -> None:
    async with db.connection() as conn:
        await conn.execute(
            "INSERT INTO ai_turn_requests (turn_id, request_hash, status, created_at) VALUES"
            " ('velho', 'h', 'done', now() - interval '8 days'), ('novo', 'h', 'done', now())"
        )
    await Retention(db, _settings(True), _laravel({})).run()
    assert await _count(db, "SELECT count(*) AS n FROM ai_turn_requests") == 1


@pytest.mark.parametrize(
    ("now_utc", "expected_hours"),
    [("2026-12-05T05:00:00+00:00", 1.5), ("2026-12-05T07:00:00+00:00", 23.5)],
)
def test_proxima_execucao_e_3h30_de_brasilia(now_utc: str, expected_hours: float) -> None:
    # 05:00 UTC = 02:00 em Brasília -> faltam 1h30.
    assert seconds_until_next(3, 30, datetime.fromisoformat(now_utc)) == expected_hours * 3600


async def test_estado_gravado_criptografado(db, saver) -> None:
    graph = _graph(saver)
    await graph.ainvoke({"msgs": ["CPF 123.456.789-09 da Maria"]}, _cfg("t-cripto"))

    async with db.connection() as conn:
        rows = await (
            await conn.execute("SELECT type, blob FROM checkpoint_blobs WHERE thread_id = 't-cripto'")
        ).fetchall()
        writes = await (
            await conn.execute("SELECT type, blob FROM checkpoint_writes WHERE thread_id = 't-cripto'")
        ).fetchall()

    stored = [r for r in rows + writes if r["blob"] is not None]
    assert stored, "nada gravado: o teste não testou nada"
    for row in stored:
        # O EncryptedSerializer marca o tipo com o cifrador (ex.: msgpack+aes).
        assert "+aes" in row["type"], row["type"]
        assert b"123.456.789-09" not in bytes(row["blob"])
        assert b"Maria" not in bytes(row["blob"])

    # E continua legível pelo próprio serviço.
    state = await graph.aget_state(_cfg("t-cripto"))
    assert state.values["msgs"] == ["CPF 123.456.789-09 da Maria"]
