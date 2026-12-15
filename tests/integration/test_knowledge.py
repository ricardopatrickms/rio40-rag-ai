"""Rotas de conhecimento (etapa 4) de ponta a ponta, com o Qdrant de verdade
(coleção própria da execução) e embeddings falsos e determinísticos."""

import hashlib
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from kontaty_ai.api.security import signed_headers
from kontaty_ai.main import create_app
from kontaty_ai.rag import search as search_module
from kontaty_ai.rag.indexer import POINT_NAMESPACE, point_id
from kontaty_ai.rag.store import KnowledgeStore
from kontaty_ai.settings import get_settings
from tests.fake_gemini import FakeEmbeddings

PLANOS = (
    "O plano básico custa R$ 99 por mês e inclui um agente de atendimento.\n\n"
    "O plano anual tem desconto de 20% e inclui suporte prioritário."
)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def material(ws: int, agent: int, material_id: int, *, version: int = 1, content: str = PLANOS, **extra):
    return {
        "workspace_id": ws,
        "agent_id": agent,
        "material_id": material_id,
        "version": version,
        "content_hash": _hash(content),
        "title": extra.pop("title", "Planos"),
        "category": extra.pop("category", None),
        "content": content,
        "attachment": extra.pop("attachment", None),
        **extra,
    }


def search_body(ws: int, agent: int, query: str = "quanto custa o plano anual", **extra):
    return {
        "workspace_id": ws,
        "agent_id": agent,
        "mode": "on",
        "contact_ref": "c-1",
        "query": query,
        **extra,
    }


class Api:
    def __init__(self, client: TestClient, app) -> None:
        self.client = client
        self.app = app
        self.fake = FakeEmbeddings()
        app.state.embedder = self.fake.client()

    def call(self, method: str, path: str, payload: dict):
        body = json.dumps(payload).encode()
        headers = signed_headers("k1", "test-secret-0123456789", method, path, body)
        return self.client.request(
            method, path, content=body, headers={**headers, "Content-Type": "application/json"}
        )

    def index(self, payload: dict):
        return self.call("POST", "/v1/knowledge/materials", payload)

    def search(self, payload: dict):
        return self.call("POST", "/v1/knowledge/search", payload)

    def stats(self, ws: int, agent: int | None = None):
        r = self.call("POST", "/v1/knowledge/stats", {"workspace_id": ws, "agent_id": agent})
        assert r.status_code == 200, r.text
        return r.json()

    @property
    def store(self) -> KnowledgeStore:
        return self.app.state.knowledge_store


@pytest.fixture
def api():
    app = create_app()
    with TestClient(app) as c:
        yield Api(c, app)


# Indexação --------------------------------------------------------------


def test_indexa_e_responde_no_contrato(api, new_ids) -> None:
    ws, agent, mat = new_ids(3)
    r = api.index(
        material(
            ws,
            agent,
            mat,
            category="Planos",
            attachment={"name": "t.pdf", "type": "application/pdf", "description": "Tabela de preços"},
        )
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert data == {
        "material_id": mat,
        "version": 1,
        "chunk_count": 1,
        "reused": False,
        "embedding_model": "gemini-embedding-2",
        "usage": data["usage"],
        "trace_id": None,
    }
    assert len(data["usage"]) == 1
    line = data["usage"][0]
    assert line["kind"] == "embedding" and line["model"] == "gemini-embedding-2"
    assert line["total_tokens"] == line["input_tokens"] > 0
    assert line["output_tokens"] == line["cached_tokens"] == line["thoughts_tokens"] == 0
    # O texto do embedding tem o prefixo de documento e a descrição do arquivo.
    assert api.fake.texts == [f"title: Planos | text: {PLANOS}\n\nO que há no arquivo: Tabela de preços"]


async def test_payload_e_id_deterministico(api, store, new_ids) -> None:
    ws, agent, mat = new_ids(3)
    assert api.index(material(ws, agent, mat, category="Planos")).status_code == 200

    pid = point_id(ws, agent, mat, 1, 0)
    assert pid == str(uuid.uuid5(POINT_NAMESPACE, f"{ws}:{agent}:{mat}:1:0"))
    assert pid == point_id(ws, agent, mat, 1, 0)
    assert str(POINT_NAMESPACE) == "6f1c2d9e-3b0a-5c4e-9f7d-2a8b1e0c4d53"

    # O store da aplicação roda no laço do TestClient: aqui vale o da sessão.
    [record] = await store._client.retrieve(store.collection, ids=[pid], with_payload=True)
    payload = record.payload
    assert payload | {"indexed_at": "x"} == {
        "workspace_id": str(ws),
        "agent_id": str(agent),
        "material_id": mat,
        "chunk_id": 0,
        "material_version": 1,
        "embedding_model": "gemini-embedding-2",
        "text": PLANOS,
        "title": "Planos",
        "category": "Planos",
        "source": "material",
        "has_attachment": False,
        "content_hash": _hash(PLANOS),
        "indexed_at": "x",
    }
    assert "T" in payload["indexed_at"]


def test_reindexar_a_mesma_versao_reaproveita_sem_chamar_o_gemini(api, new_ids) -> None:
    ws, agent, mat = new_ids(3)
    first = api.index(material(ws, agent, mat)).json()
    calls = len(api.fake.requests)

    again = api.index(material(ws, agent, mat))
    assert again.status_code == 200
    data = again.json()
    assert data["reused"] is True
    assert data["chunk_count"] == first["chunk_count"]
    assert data["usage"] == []
    assert len(api.fake.requests) == calls
    assert api.stats(ws)["points"] == first["chunk_count"]


def test_versao_nova_apaga_a_antiga(api, new_ids, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "rag_chunk_size", 200)
    monkeypatch.setattr(get_settings(), "rag_chunk_overlap", 20)
    ws, agent, mat = new_ids(3)
    longo = " ".join(f"Frase {i} sobre o plano." for i in range(60))
    v1 = api.index(material(ws, agent, mat, content=longo)).json()
    assert v1["chunk_count"] > 3

    v2 = api.index(material(ws, agent, mat, version=2, content=PLANOS)).json()
    assert v2["reused"] is False and v2["chunk_count"] == 1
    stats = api.stats(ws)
    assert stats == {
        "points": 1,
        "materials": [{"material_id": mat, "agent_id": agent, "version": 2, "chunks": 1}],
    }


def test_versao_antiga_depois_da_nova_e_recusada(api, new_ids) -> None:
    ws, agent, mat = new_ids(3)
    assert api.index(material(ws, agent, mat, version=3)).status_code == 200
    calls = len(api.fake.requests)

    r = api.index(material(ws, agent, mat, version=2, content="outro texto"))
    assert r.status_code == 409
    assert r.json() == {"code": "stale_version", "message": r.json()["message"], "retryable": False}
    assert len(api.fake.requests) == calls
    assert api.stats(ws)["materials"][0]["version"] == 3


def test_material_vazio_apaga_e_responde_zero(api, new_ids) -> None:
    ws, agent, mat = new_ids(3)
    api.index(material(ws, agent, mat))
    r = api.index(material(ws, agent, mat, version=2, content="  "))
    assert r.status_code == 200
    assert r.json()["chunk_count"] == 0 and r.json()["usage"] == []
    assert api.stats(ws) == {"points": 0, "materials": []}


def test_material_com_mais_de_200_pedacos_e_recusado(api, new_ids, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "rag_chunk_size", 100)
    monkeypatch.setattr(get_settings(), "rag_chunk_overlap", 0)
    ws, agent, mat = new_ids(3)
    r = api.index(material(ws, agent, mat, content=" ".join(f"Frase {i} do material." for i in range(1500))))
    assert r.status_code == 422
    assert r.json()["code"] == "invalid_request"
    assert api.fake.requests == []


def test_lotes_de_100_com_uma_linha_de_consumo_por_lote(api, new_ids, monkeypatch) -> None:
    monkeypatch.setattr(get_settings(), "rag_chunk_size", 100)
    monkeypatch.setattr(get_settings(), "rag_chunk_overlap", 0)
    ws, agent, mat = new_ids(3)
    content = "\n\n".join(
        f"Parágrafo {i} sobre o plano anual com desconto e suporte prioritário." for i in range(150)
    )
    r = api.index(material(ws, agent, mat, content=content))
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["chunk_count"] == 150
    assert [len(b["requests"]) for b in api.fake.bodies] == [100, 50]
    assert len(data["usage"]) == 2 and all(u["kind"] == "embedding" for u in data["usage"])
    assert api.stats(ws)["points"] == 150


def test_treinamento_embeda_a_fala_do_cliente(api, new_ids) -> None:
    ws, agent, mat = new_ids(3)
    content = (
        "Quando o cliente disser algo como:\n«Tem desconto à vista?»\n\nOrientação da equipe:\nOfereça 5%."
    )
    r = api.index(
        material(ws, agent, mat, content=content, title="Tem desconto à vista?", category="Treinamento")
    )
    assert r.json()["chunk_count"] == 1
    assert api.fake.texts == ["title: Tem desconto à vista? | text: Tem desconto à vista?"]

    hits = api.search(search_body(ws, agent, "tem desconto à vista")).json()["results"]
    assert hits[0]["text"] == content
    assert hits[0]["category"] == "Treinamento"


# Busca --------------------------------------------------------------------


def test_busca_responde_no_contrato(api, new_ids) -> None:
    ws, agent = new_ids(2)
    m1, m2 = new_ids(2)
    api.index(material(ws, agent, m1, title="Planos", content=PLANOS))
    api.index(
        material(ws, agent, m2, title="Horário", content="Atendemos de segunda a sexta, das 9h às 18h.")
    )
    calls = len(api.fake.requests)

    r = api.search(search_body(ws, agent, "quanto custa o plano anual com desconto", k=5))
    assert r.status_code == 200, r.text
    data = r.json()
    assert len(api.fake.requests) == calls + 1
    assert api.fake.texts[-1] == "task: search result | query: quanto custa o plano anual com desconto"
    assert set(data) == {"results", "embedding_model", "usage", "timings_ms", "trace_id"}
    assert data["embedding_model"] == "gemini-embedding-2"
    assert len(data["usage"]) == 1 and data["usage"][0]["kind"] == "embedding"
    assert set(data["timings_ms"]) == {"embed", "search"}
    results = data["results"]
    assert results[0]["material_id"] == m1
    assert set(results[0]) == {
        "material_id",
        "chunk_id",
        "material_version",
        "score",
        "title",
        "category",
        "text",
        "has_attachment",
    }
    scores = [x["score"] for x in results]
    assert scores == sorted(scores, reverse=True)


def test_busca_respeita_k_e_min_score(api, new_ids) -> None:
    ws, agent = new_ids(2)
    # Cada material repete mais palavras da consulta: scores diferentes.
    words = ["plano", "anual", "custa", "quanto"]
    for i, mat in enumerate(new_ids(4)):
        api.index(
            material(ws, agent, mat, content=f"Material {i}: {' '.join(words[: i + 1])} e outras coisas.")
        )
    assert len(api.search(search_body(ws, agent, k=2)).json()["results"]) == 2
    all_hits = api.search(search_body(ws, agent, k=20)).json()["results"]
    assert len(all_hits) == 4
    cut = (all_hits[0]["score"] + all_hits[-1]["score"]) / 2
    filtered = api.search(search_body(ws, agent, k=20, min_score=cut)).json()["results"]
    assert 0 < len(filtered) < 4 and all(h["score"] >= cut for h in filtered)


# Isolamento (o teste mais importante) ------------------------------------


def test_isolamento_entre_workspaces_e_agentes(api, new_ids) -> None:
    ws_a, ws_b = new_ids(2)
    a1, a2, b1 = new_ids(3)
    m1, m2 = new_ids(2)
    # Materiais quase iguais. O id do material é único no Laravel (um material
    # é de um agente só); aqui o A1 e o B1 repetem os mesmos ids, em
    # workspaces diferentes, para forçar a colisão.
    owners = {(ws_a, a1): ("A1", m1, m1 + 1), (ws_a, a2): ("A2", m2, m2 + 1), (ws_b, b1): ("B1", m1, m1 + 1)}
    for (ws, agent), (tag, first, second) in owners.items():
        r = api.index(material(ws, agent, first, content=f"{PLANOS} Código interno {tag}."))
        assert r.status_code == 200, r.text
        r = api.index(material(ws, agent, second, content=f"Horários {tag}: das 9h às 18h. {PLANOS}"))
        assert r.status_code == 200, r.text

    queries = ["quanto custa o plano anual", f"{PLANOS} Código interno A1", "Código interno B1", "horários"]
    for (ws, agent), (tag, *_) in owners.items():
        for q in queries:
            results = api.search(search_body(ws, agent, q, k=20)).json()["results"]
            # Todas as consultas acham algo do próprio dono (score 0 fica de fora).
            assert 1 <= len(results) <= 2, (tag, q)
            for hit in results:
                assert tag in hit["text"], f"{tag} recebeu pedaço de outro dono: {hit['text'][-30:]}"

    # Agente de outro workspace, com o workspace errado: nada.
    assert api.search(search_body(ws_a, b1, k=20)).json()["results"] == []
    assert api.search(search_body(ws_b, a1, k=20)).json()["results"] == []

    def total(ws, agent=None):
        return api.stats(ws, agent)["points"]

    assert (total(ws_a), total(ws_b)) == (4, 2)
    # Stats também só vê o próprio dono.
    assert {m["agent_id"] for m in api.stats(ws_a)["materials"]} == {a1, a2}
    assert {m["agent_id"] for m in api.stats(ws_a, a2)["materials"]} == {a2}
    assert api.stats(ws_b, a1) == {"points": 0, "materials": []}

    # Remover o material m1 no workspace A não toca no m1 do workspace B.
    r = api.call("DELETE", f"/v1/knowledge/materials/{m1}", {"workspace_id": ws_a})
    assert r.status_code == 200 and r.json() == {"deleted": True}
    assert (total(ws_a), total(ws_b)) == (3, 2)
    hits = api.search(search_body(ws_b, b1, "Código interno B1", k=20)).json()["results"]
    assert m1 in {h["material_id"] for h in hits}

    # Remover o agente A1 de dentro do workspace B não apaga nada.
    api.call("DELETE", f"/v1/knowledge/agents/{a1}", {"workspace_id": ws_b})
    assert (total(ws_a), total(ws_b)) == (3, 2)
    api.call("DELETE", f"/v1/knowledge/agents/{a1}", {"workspace_id": ws_a})
    assert (total(ws_a, a1), total(ws_a, a2), total(ws_b)) == (0, 2, 2)

    # Remover o workspace A não toca no B.
    r = api.call("DELETE", f"/v1/knowledge/workspaces/{ws_a}", {"workspace_id": ws_a})
    assert r.status_code == 200
    assert (total(ws_a), total(ws_b)) == (0, 2)
    assert len(api.search(search_body(ws_b, b1, k=20)).json()["results"]) == 2

    # Apagar o que não existe também responde 200.
    assert api.call("DELETE", f"/v1/knowledge/workspaces/{ws_a}", {"workspace_id": ws_a}).status_code == 200
    assert api.call("DELETE", "/v1/knowledge/materials/123", {"workspace_id": ws_a}).status_code == 200
    api.call("DELETE", f"/v1/knowledge/workspaces/{ws_b}", {"workspace_id": ws_b})


def test_material_que_muda_de_agente_sai_do_agente_antigo(api, new_ids) -> None:
    ws, a1, a2, mat = new_ids(4)
    api.index(material(ws, a1, mat))
    r = api.index(material(ws, a2, mat, version=2))
    assert r.status_code == 200
    assert api.stats(ws)["materials"] == [{"material_id": mat, "agent_id": a2, "version": 2, "chunks": 1}]
    assert api.search(search_body(ws, a1)).json()["results"] == []


def test_remover_workspace_com_corpo_diferente_e_recusado(api, new_ids) -> None:
    ws_a, ws_b, agent, mat = new_ids(4)
    api.index(material(ws_b, agent, mat))
    r = api.call("DELETE", f"/v1/knowledge/workspaces/{ws_b}", {"workspace_id": ws_a})
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    assert api.stats(ws_b)["points"] == 1


def test_conferencia_depois_da_busca_descarta_ponto_de_outro_dono(api, new_ids, monkeypatch) -> None:
    ws, agent, other = new_ids(3)
    mat = new_ids(1)[0]
    api.index(material(ws, agent, mat))
    store = api.store
    real_search = store.search

    async def leaky_search(workspace_id, agent_id, vector, *, limit, score_threshold):
        points = await real_search(
            workspace_id, agent_id, vector, limit=limit, score_threshold=score_threshold
        )
        good = points[0]
        foreign_ws = good.model_copy(
            update={
                "id": "11111111-1111-1111-1111-111111111111",
                "score": 0.99,
                "payload": {**good.payload, "workspace_id": str(other), "text": "SEGREDO-OUTRO-WS"},
            }
        )
        foreign_agent = good.model_copy(
            update={
                "id": "22222222-2222-2222-2222-222222222222",
                "score": 0.98,
                "payload": {**good.payload, "agent_id": str(other), "text": "SEGREDO-OUTRO-AGENTE"},
            }
        )
        int_ws = good.model_copy(
            update={
                "id": "33333333-3333-3333-3333-333333333333",
                "payload": {**good.payload, "workspace_id": ws},
            }
        )
        return [foreign_ws, foreign_agent, int_ws, *points]

    events = []

    class Recorder:
        def error(self, event, **kw):
            events.append((event, kw))

        def info(self, event, **kw):
            pass

    monkeypatch.setattr(store, "search", leaky_search)
    monkeypatch.setattr(search_module, "log", Recorder())

    r = api.search(search_body(ws, agent))
    assert r.status_code == 200
    results = r.json()["results"]
    assert [x["material_id"] for x in results] == [mat]
    assert "SEGREDO" not in r.text
    assert [e for e, _ in events] == ["rag_isolation_violation"] * 3
    for _, kw in events:
        assert "SEGREDO" not in json.dumps(kw) and PLANOS[:20] not in json.dumps(kw)


# Erros ---------------------------------------------------------------------


@pytest.fixture
def qdrant_down(api):
    settings = get_settings().model_copy(update={"qdrant_url": "http://127.0.0.1:1", "qdrant_timeout": 1})
    api.app.state.knowledge_store = KnowledgeStore(settings)
    return api


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("POST", "/v1/knowledge/materials", material(7, 3, 11)),
        ("POST", "/v1/knowledge/search", search_body(7, 3)),
        ("POST", "/v1/knowledge/stats", {"workspace_id": 7}),
        ("DELETE", "/v1/knowledge/materials/11", {"workspace_id": 7}),
        ("DELETE", "/v1/knowledge/agents/3", {"workspace_id": 7}),
        ("DELETE", "/v1/knowledge/workspaces/7", {"workspace_id": 7}),
    ],
)
def test_qdrant_fora_do_ar_vira_503(qdrant_down, method, path, payload) -> None:
    r = qdrant_down.call(method, path, payload)
    assert r.status_code == 503
    assert r.json() == {
        "code": "vector_store_unavailable",
        "message": "Base de conhecimento indisponível",
        "retryable": True,
    }


def test_health_mostra_a_colecao(api) -> None:
    data = api.client.get("/health/ready").json()
    assert data["checks"]["knowledge"] == {
        "collection": get_settings().qdrant_collection,
        "ready": True,
        "dimensions": 768,
        "embedding_model": "gemini-embedding-2",
    }


def test_health_com_colecao_fora_fica_degradado(qdrant_down) -> None:
    data = qdrant_down.client.get("/health/ready").json()
    assert data["checks"]["knowledge"]["ready"] is False


@pytest.mark.parametrize(
    ("status", "code", "http", "retryable"),
    [
        (400, "llm_rejected", 502, False),
        (402, "llm_quota", 502, False),
        (429, "llm_rate_limited", 503, True),
        (500, "llm_unavailable", 503, True),
    ],
)
def test_erro_do_gemini_no_embedding(api, new_ids, status, code, http, retryable) -> None:
    ws, agent, mat = new_ids(3)
    secret = "Conteúdo confidencial do material número um sobre o preço especial"
    api.fake.queue = [status]
    r = api.index(material(ws, agent, mat, content=secret))
    assert r.status_code == http
    assert r.json() == {"code": code, "message": r.json()["message"], "retryable": retryable}
    assert "confidencial" not in r.text and "preço especial" not in r.text
    assert api.stats(ws)["points"] == 0

    api.fake.queue = [status]
    r = api.search(search_body(ws, agent, "Maria quer saber do preço especial"))
    assert r.status_code == http and r.json()["code"] == code
    assert "Maria" not in r.text and "preço especial" not in r.text


def test_entrada_invalida(api, new_ids) -> None:
    ws, agent, mat = new_ids(3)
    bad = [
        material(ws, agent, mat, content_hash="xyz"),
        material(ws, agent, mat, version=0),
        material(ws, agent, mat, content="a" * 200_001),
        {**material(ws, agent, mat), "agent_id": None},
    ]
    for body in bad:
        r = api.index(body)
        assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    for body in [
        search_body(ws, agent, ""),
        search_body(ws, agent, "a" * 4001),
        search_body(ws, agent, k=21),
        search_body(ws, agent, min_score=1.5),
        {**search_body(ws, agent), "agent_id": None},
        {**search_body(ws, agent), "mode": "off"},
    ]:
        r = api.search(body)
        assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    assert api.fake.requests == []


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("POST", "/v1/knowledge/materials", material(7, 3, 11)),
        ("POST", "/v1/knowledge/search", search_body(7, 3)),
        ("POST", "/v1/knowledge/stats", {"workspace_id": 7}),
        ("DELETE", "/v1/knowledge/materials/11", {"workspace_id": 7}),
        ("DELETE", "/v1/knowledge/agents/3", {"workspace_id": 7}),
        ("DELETE", "/v1/knowledge/workspaces/7", {"workspace_id": 7}),
    ],
)
def test_rotas_sem_assinatura_sao_recusadas(api, method, path, payload) -> None:
    r = api.client.request(method, path, json=payload)
    assert r.status_code == 401 and r.json()["code"] == "missing_signature"
    body = json.dumps(payload).encode()
    headers = signed_headers("k1", "outro-segredo", method, path, body)
    r = api.client.request(
        method, path, content=body, headers={**headers, "Content-Type": "application/json"}
    )
    assert r.status_code == 401 and r.json()["code"] == "invalid_signature"
    assert api.fake.requests == []
