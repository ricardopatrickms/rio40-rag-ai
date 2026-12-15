"""Regras do store.py que não precisam de rede: filtro obrigatório e porta única."""

import pathlib
import re

import pytest

from kontaty_ai.rag.store import KnowledgeStore, NewPoint, tenant_conditions
from kontaty_ai.settings import get_settings

SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "kontaty_ai"


def test_so_o_store_importa_o_cliente_do_qdrant() -> None:
    offenders = [
        str(p.relative_to(SRC))
        for p in SRC.rglob("*.py")
        if re.search(r"^\s*(from|import)\s+qdrant_client", p.read_text(), re.MULTILINE)
    ]
    assert offenders == ["rag/store.py"]


@pytest.mark.parametrize("bad", [None, 0, -1, True, "7"])
def test_filtro_exige_workspace_valido(bad) -> None:
    with pytest.raises(ValueError):
        tenant_conditions(bad)
    with pytest.raises(ValueError):
        tenant_conditions(7, bad if bad is not None else 0)


def test_filtro_usa_texto() -> None:
    ws, agent = tenant_conditions(7, 3)
    assert (ws.key, ws.match.value) == ("workspace_id", "7")
    assert (agent.key, agent.match.value) == ("agent_id", "3")


async def test_operacoes_sem_workspace_nao_chegam_ao_qdrant() -> None:
    class Exploding:
        def __getattr__(self, name):
            raise AssertionError(f"chamou o Qdrant: {name}")

    store = KnowledgeStore(get_settings(), client=Exploding())
    store.ready = True
    for call in (
        store.delete_workspace(None),
        store.delete_agent(7, None),
        store.delete_material(None, 1),
        store.count(None),
        store.search(7, None, [0.0], limit=1, score_threshold=0),
        store.search(None, 3, [0.0], limit=1, score_threshold=0),
        store.material_versions(0),
        store.upsert(7, [NewPoint("x", [0.0], {"workspace_id": "8", "agent_id": "3"})]),
        store.upsert(7, [NewPoint("x", [0.0], {"workspace_id": "7"})]),
    ):
        with pytest.raises(ValueError):
            await call
