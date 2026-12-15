"""As rotas da etapa 7 de ponta a ponta, com o Gemini falso e o Postgres de teste.

Copiloto, revisão e treino seguem o caminho das funcionalidades sem estado.
O assistente guarda as contents cifradas entre as rodadas: aqui se confere a
ida e volta com o /resume, a sombra de uma rodada só, os erros 404/422, a
validade de 15 minutos e as linhas de `usage`.
"""

import json

import pytest
from fastapi.testclient import TestClient

from kontaty_ai.api.security import signed_headers
from kontaty_ai.main import create_app
from kontaty_ai.persistence import db as dbmod
from tests.fake_gemini import USAGE, FakeGemini, text_response

COMMON = {"workspace_id": 7, "agent_id": None, "mode": "on", "contact_ref": "c-1"}

CASES = {
    "/v1/copilot/chat": (
        {
            "company_sections": [],
            "triage_script": None,
            "materials": [],
            "knowledge_mode": "full",
            "contact": {"name": "Carla", "status": "espera"},
            "conversation": [{"who": "Lead", "text": "quanto custa?"}],
            "history": [],
            "message": "O que ela quer?",
        },
        "  Saber o preço.  ",
        {"text": "Saber o preço."},
        "copilot_chat@1",
    ),
    "/v1/copilot/suggest": (
        {
            "contact": {"name": "Carla", "first_name": "Carla", "status": "espera", "is_customer": False},
            "conversation": "[05/12 10:00] Cliente: oi",
            "situation": {
                "queue_label": "em espera",
                "since_label": "agora mesmo",
                "hot": True,
                "attending": False,
                "has_conversation": True,
                "last_is_ours": False,
                "minutes_since_ours": None,
            },
            "previous": [],
        },
        "Quer conhecer numa aula?",
        {"text": "Quer conhecer numa aula?"},
        "copilot_suggest@1",
    ),
    "/v1/reviews/conversations": (
        {
            "agent": {"name": "Sofia", "objective": None, "script": None, "collect_fields": []},
            "materials": [],
            "trained": [],
            "avoid": [],
            "transcript": "CONVERSA COM: Carla",
            "max_findings": 4,
            "known_names": ["Carla"],
        },
        json.dumps(
            {
                "veredito": "Foi bem.",
                "nota": 4,
                "achados": [{"tipo": "observacao", "titulo": "t", "detalhe": "d"}],
            }
        ),
        {
            "veredito": "Foi bem.",
            "nota": 4,
            "achados": [{"tipo": "observacao", "titulo": "t", "detalhe": "d"}],
        },
        "review@1",
    ),
    "/v1/training/interpret": (
        {"observation": "Foi longo.", "question": "preço?", "reply": "R$ 290...", "before": None},
        json.dumps(
            {"gatilho": "cliente pede preço", "tipo": "situacao", "orientacao": "Pergunte o objetivo."}
        ),
        {"gatilho": "cliente pede preço", "tipo": "situacao", "orientacao": "Pergunte o objetivo."},
        "training_interpret@1",
    ),
}


async def _sql(query: str, params: tuple = ()) -> list[dict]:
    """Roda no laço do TestClient, com o pool que a aplicação abriu."""
    async with dbmod.pool().connection() as conn:
        cur = await conn.execute(query, params)
        return await cur.fetchall() if cur.description else []


@pytest.fixture
def api(db):
    app = create_app()
    with TestClient(app) as c:
        c.portal.call(_sql, "TRUNCATE ai_assistant_turns")
        yield c, app, lambda q, p=(): c.portal.call(_sql, q, p)


def _signed(client: TestClient, path: str, payload: dict):
    body = json.dumps(payload).encode()
    headers = signed_headers("k1", "test-secret-0123456789", "POST", path, body)
    return client.post(path, content=body, headers={**headers, "Content-Type": "application/json"})


def _use(app, fake: FakeGemini) -> None:
    app.state.gemini = fake.client()


@pytest.mark.parametrize("path", list(CASES))
def test_rota_responde_no_contrato(api, path) -> None:
    client, app, _ = api
    fields, model_text, expected, version = CASES[path]
    fake = FakeGemini(text_response(model_text))
    _use(app, fake)

    r = _signed(client, path, {**COMMON, **fields})

    assert r.status_code == 200, r.text
    data = r.json()
    assert {k: data[k] for k in expected} == expected
    assert data["prompt_version"] == version
    assert data["model"] == "gemini-3.5-flash-lite"
    assert len(data["usage"]) == 1
    assert data["usage"][0]["total_tokens"] == 155
    assert len(fake.requests) == 1


@pytest.mark.parametrize("path", list(CASES))
def test_rota_sem_assinatura_e_recusada(api, path) -> None:
    client, app, _ = api
    fake = FakeGemini()
    _use(app, fake)
    r = client.post(path, json={**COMMON, **CASES[path][0]})
    assert r.status_code == 401
    assert fake.requests == []


def test_treino_fora_do_esquema(api) -> None:
    client, app, _ = api
    _use(app, FakeGemini(text_response(json.dumps({"gatilho": "g", "tipo": "x", "orientacao": "o"}))))
    r = _signed(client, "/v1/training/interpret", {**COMMON, **CASES["/v1/training/interpret"][0]})
    assert r.status_code == 502
    assert r.json()["code"] == "llm_invalid_output"


# --- Assistente ---------------------------------------------------------------

TOOLS = [
    {"name": "list_pipelines", "description": "Lista os funis."},
    {"name": "search_people", "description": "Busca.", "parameters": {"type": "object"}},
]
CONTENTS = [{"role": "user", "parts": [{"text": "quais funis eu tenho?"}]}]


def _turn(turn_id: str = "turn-1", mode: str = "on") -> dict:
    return {
        "turn_id": turn_id,
        "workspace_id": 7,
        "user_ref": "u-abc",
        "mode": mode,
        "prompt_vars": {"workspace_name": "Escola", "company_ours": None, "can_prospect": False},
        "tools": TOOLS,
        "contents": CONTENTS,
    }


def _calls_response(*calls: dict, text: str | None = None, usage: dict | None = None) -> dict:
    parts = []
    if text:
        parts.append({"text": text})
    for i, c in enumerate(calls):
        part = {"functionCall": c}
        if i == 0:
            part["thoughtSignature"] = "assinatura-opaca=="
        parts.append(part)
    return {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": usage or USAGE,
    }


def test_assistente_ida_e_volta_com_resume(api) -> None:
    client, app, sql = api
    second_usage = {**USAGE, "totalTokenCount": 300}
    fake = FakeGemini(
        _calls_response({"name": "list_pipelines"}, {"name": "search_people", "args": {"query": "Ana"}}),
        text_response("  Você tem o funil Vendas.  ", usage=second_usage),
    )
    _use(app, fake)

    r = _signed(client, "/v1/assistant/turns", _turn())
    assert r.status_code == 200, r.text
    first = r.json()
    assert first["status"] == "awaiting_tools"
    assert first["round"] == 1
    assert first["prompt_version"] == "assistant@1"
    assert [(c["name"], c["args"]) for c in first["calls"]] == [
        ("list_pipelines", {}),
        ("search_people", {"query": "Ana"}),
    ]
    ids = [c["call_id"] for c in first["calls"]]
    assert len(set(ids)) == 2 and all(len(i) == 32 for i in ids)
    assert len(first["usage"]) == 1 and first["usage"][0]["total_tokens"] == 155

    body1 = fake.bodies[0]
    assert body1["tools"] == [{"functionDeclarations": TOOLS}]
    assert body1["contents"] == CONTENTS
    assert body1["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}

    # Resultados fora de ordem: as respostas vão na ordem das chamadas.
    path = "/v1/assistant/turns/turn-1/resume"
    results = [
        {
            "call_id": ids[1],
            "name": "search_people",
            "response": {"ok": True, "label": "Busca", "people": []},
        },
        {"call_id": ids[0], "name": "list_pipelines", "response": {"ok": True, "label": "Funis"}},
    ]
    r = _signed(client, path, {"turn_id": "turn-1", "results": results})
    assert r.status_code == 200, r.text
    second = r.json()
    assert second == {
        **second,
        "status": "replied",
        "text": "Você tem o funil Vendas.",
        "calls": [],
        "round": 2,
    }
    assert len(second["usage"]) == 1 and second["usage"][0]["total_tokens"] == 300

    body2 = fake.bodies[1]
    model_turn = _calls_response(
        {"name": "list_pipelines"}, {"name": "search_people", "args": {"query": "Ana"}}
    )["candidates"][0]["content"]
    assert body2["contents"] == [
        *CONTENTS,
        model_turn,  # exatamente como veio, com a assinatura de pensamento
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"name": "list_pipelines", "response": {"ok": True, "label": "Funis"}}},
                {
                    "functionResponse": {
                        "name": "search_people",
                        "response": {"ok": True, "label": "Busca", "people": []},
                    }
                },
            ],
        },
    ]
    assert body2["systemInstruction"] == body1["systemInstruction"]

    # Respondido: o estado sai da tabela; outro resume dá 404.
    r = _signed(client, path, {"turn_id": "turn-1", "results": results})
    assert r.status_code == 404
    assert r.json() == {
        "code": "assistant_turn_not_found",
        "message": r.json()["message"],
        "retryable": False,
    }


def test_assistente_estado_cifrado_no_banco(api) -> None:
    client, app, sql = api
    _use(app, FakeGemini(_calls_response({"name": "search_people", "args": {"query": "Mariana Segredo"}})))
    r = _signed(client, "/v1/assistant/turns", _turn("turn-cifrado"))
    assert r.json()["status"] == "awaiting_tools"

    (row,) = sql(
        "SELECT state, state_type, round, expires_at - now() AS ttl FROM ai_assistant_turns WHERE turn_id = %s",
        ("turn-cifrado",),
    )
    assert row["round"] == 1
    assert "aes" in row["state_type"]
    assert b"Mariana" not in bytes(row["state"])
    assert b"quais funis" not in bytes(row["state"])
    assert 14 * 60 < row["ttl"].total_seconds() <= 15 * 60


def test_assistente_call_id_desconhecido_e_422(api) -> None:
    client, app, _ = api
    _use(app, FakeGemini(_calls_response({"name": "list_pipelines"})))
    first = _signed(client, "/v1/assistant/turns", _turn("turn-422")).json()
    path = "/v1/assistant/turns/turn-422/resume"

    bad = {"call_id": "naoexiste", "name": "list_pipelines", "response": {"ok": True}}
    r = _signed(client, path, {"turn_id": "turn-422", "results": [bad]})
    assert r.status_code == 422
    assert r.json()["code"] == "invalid_request"

    # turn_id do corpo diferente do da rota também é 422.
    good = {"call_id": first["calls"][0]["call_id"], "name": "list_pipelines", "response": {"ok": True}}
    r = _signed(client, path, {"turn_id": "outro", "results": [good]})
    assert r.status_code == 422

    # O turno continua válido depois dos erros.
    _use(app, FakeGemini(text_response("Pronto.")))
    r = _signed(client, path, {"turn_id": "turn-422", "results": [good]})
    assert r.status_code == 200
    assert r.json()["status"] == "replied"


def test_assistente_turno_desconhecido_e_404(api) -> None:
    client, app, _ = api
    fake = FakeGemini()
    _use(app, fake)
    r = _signed(
        client,
        "/v1/assistant/turns/nunca-existiu/resume",
        {"turn_id": "nunca-existiu", "results": [{"call_id": "c1", "name": "x", "response": {}}]},
    )
    assert r.status_code == 404
    assert r.json()["code"] == "assistant_turn_not_found"
    assert fake.requests == []


def test_assistente_turno_vencido_e_404(api) -> None:
    client, app, sql = api
    _use(app, FakeGemini(_calls_response({"name": "list_pipelines"})))
    first = _signed(client, "/v1/assistant/turns", _turn("turn-velho")).json()

    sql("UPDATE ai_assistant_turns SET expires_at = now() - interval '1 second' WHERE turn_id = 'turn-velho'")
    fake = FakeGemini()
    _use(app, fake)
    result = {"call_id": first["calls"][0]["call_id"], "name": "list_pipelines", "response": {"ok": True}}
    r = _signed(
        client, "/v1/assistant/turns/turn-velho/resume", {"turn_id": "turn-velho", "results": [result]}
    )
    assert r.status_code == 404
    assert fake.requests == []

    # A próxima gravação apaga os vencidos.
    _use(app, FakeGemini(_calls_response({"name": "list_pipelines"})))
    _signed(client, "/v1/assistant/turns", _turn("turn-novo"))

    assert sql("SELECT turn_id FROM ai_assistant_turns ORDER BY turn_id") == [{"turn_id": "turn-novo"}]


def test_assistente_sombra_so_a_primeira_rodada(api) -> None:
    client, app, sql = api
    fake = FakeGemini(_calls_response({"name": "list_pipelines"}, text="Vou olhar."))
    _use(app, fake)
    r = _signed(client, "/v1/assistant/turns", _turn("turn-sombra", mode="shadow"))
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "awaiting_tools"
    assert data["text"] == "Vou olhar."
    assert data["round"] == 1
    assert len(data["usage"]) == 1

    assert sql("SELECT count(*) AS n FROM ai_assistant_turns") == [{"n": 0}]
    result = {"call_id": data["calls"][0]["call_id"], "name": "list_pipelines", "response": {"ok": True}}
    r = _signed(
        client, "/v1/assistant/turns/turn-sombra/resume", {"turn_id": "turn-sombra", "results": [result]}
    )
    assert r.status_code == 404
    assert len(fake.requests) == 1


def test_assistente_resposta_direta(api) -> None:
    client, app, _ = api
    _use(app, FakeGemini(text_response("Oi! Em que posso ajudar?")))
    r = _signed(client, "/v1/assistant/turns", _turn("turn-texto"))
    assert r.json()["status"] == "replied"
    assert r.json()["text"] == "Oi! Em que posso ajudar?"
    assert r.json()["calls"] == []
    assert r.json()["round"] == 1


def test_assistente_para_na_sexta_rodada(api) -> None:
    client, app, _ = api
    responses = [_calls_response({"name": "list_pipelines"}) for _ in range(5)]
    responses.append(_calls_response({"name": "list_pipelines"}, text="Parcial."))
    fake = FakeGemini(*responses)
    _use(app, fake)

    data = _signed(client, "/v1/assistant/turns", _turn("turn-6")).json()
    rounds = [data["round"]]
    while data["status"] == "awaiting_tools":
        result = {"call_id": data["calls"][0]["call_id"], "name": "list_pipelines", "response": {"ok": True}}
        r = _signed(client, "/v1/assistant/turns/turn-6/resume", {"turn_id": "turn-6", "results": [result]})
        assert r.status_code == 200, r.text
        data = r.json()
        rounds.append(data["round"])

    assert rounds == [1, 2, 3, 4, 5, 6]
    assert data["status"] == "replied"
    assert data["text"] == "Parcial."
    assert data["calls"] == []
    assert len(fake.requests) == 6
    # A 6ª rodada mandou as contents com 5 pares chamada/resposta.
    assert len(fake.bodies[-1]["contents"]) == 1 + 2 * 5


def test_assistente_erro_do_gemini_no_resume_mantem_o_turno(api) -> None:
    client, app, _ = api
    _use(app, FakeGemini(_calls_response({"name": "list_pipelines"})))
    first = _signed(client, "/v1/assistant/turns", _turn("turn-503")).json()
    result = {"call_id": first["calls"][0]["call_id"], "name": "list_pipelines", "response": {"ok": True}}
    path = "/v1/assistant/turns/turn-503/resume"

    _use(app, FakeGemini(503))
    r = _signed(client, path, {"turn_id": "turn-503", "results": [result]})
    assert r.status_code == 503
    assert r.json()["code"] == "llm_unavailable"

    _use(app, FakeGemini(text_response("Feito.")))
    r = _signed(client, path, {"turn_id": "turn-503", "results": [result]})
    assert r.status_code == 200
    assert r.json()["round"] == 2
