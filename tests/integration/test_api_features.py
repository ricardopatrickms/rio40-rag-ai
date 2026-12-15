"""As seis rotas da etapa 3 de ponta a ponta: assinatura, contrato de
entrada e saída, e o mapa de erros. O Gemini é o falso de tests/fake_gemini.py."""

import base64
import json

import pytest
from fastapi.testclient import TestClient

from kontaty_ai.api.security import signed_headers
from kontaty_ai.main import create_app
from tests.fake_gemini import FakeGemini, text_response

COMMON = {"workspace_id": 7, "agent_id": None, "mode": "on", "contact_ref": "c-1"}
B64 = base64.b64encode(b"bytes sinteticos").decode()

CASES = {
    "/v1/media/transcriptions": (
        {"audio_base64": B64, "mime_type": "audio/ogg"},
        "  Oi, tudo bem?  ",
        {"text": "Oi, tudo bem?", "no_speech": False},
        "transcription@1",
    ),
    "/v1/media/descriptions": (
        {"file_base64": B64, "mime_type": "application/pdf"},
        "Tabela de preços.",
        {"text": "Tabela de preços."},
        "file_description@1",
    ),
    "/v1/summaries/contact": (
        {
            "previous_summary": None,
            "messages": [{"at": "03/11 09:01", "from": "contact", "text": "oi"}],
            "known_names": ["Fulana"],
        },
        "Cliente cumprimentou.",
        {"summary": "Cliente cumprimentou."},
        "contact_memory@1",
    ),
    "/v1/summaries/company": (
        {"kind": "own", "name": "Padaria", "text": "Pães artesanais."},
        "- Empresa: Padaria.",
        {"summary": "- Empresa: Padaria."},
        "company_summary@1",
    ),
    "/v1/flows/branch": (
        {"question": "Quer?", "reply": "quero", "options": [{"label": "Sim"}, {"label": "Não"}]},
        '{"responde_a_pergunta": true, "opcao": 1}',
        {"responds": True, "option": 1},
        "flow_branch@1",
    ),
    "/v1/flows/compose": (
        {
            "lead_first_name": "Ana",
            "lead_fields": [],
            "company_sections": [],
            "campaign_context": None,
            "step_instruction": "Cumprimente.",
            "history": [],
        },
        "Oi, Ana!",
        {"text": "Oi, Ana!"},
        "flow_compose@1",
    ),
}


@pytest.fixture
def api(db):
    app = create_app()
    with TestClient(app) as c:
        yield c, app


def _signed(client: TestClient, path: str, payload: dict):
    body = json.dumps(payload).encode()
    headers = signed_headers("k1", "test-secret-0123456789", "POST", path, body)
    return client.post(path, content=body, headers={**headers, "Content-Type": "application/json"})


def _use(app, fake: FakeGemini) -> None:
    app.state.gemini = fake.client()


@pytest.mark.parametrize("path", list(CASES))
def test_rota_responde_no_contrato(api, path) -> None:
    client, app = api
    fields, model_text, expected, version = CASES[path]
    fake = FakeGemini(text_response(model_text))
    _use(app, fake)

    r = _signed(client, path, {**COMMON, **fields})

    assert r.status_code == 200, r.text
    data = r.json()
    assert {k: data[k] for k in expected} == expected
    assert data["prompt_version"] == version
    assert data["model"] == "gemini-3.5-flash-lite"
    assert data["trace_id"] is None  # Langfuse desligado nos testes
    assert len(data["usage"]) == 1
    assert data["usage"][0]["total_tokens"] == 155
    assert len(fake.requests) == 1


@pytest.mark.parametrize("path", list(CASES))
def test_rota_sem_assinatura_e_recusada(api, path) -> None:
    client, app = api
    fake = FakeGemini()
    _use(app, fake)
    r = client.post(path, json={**COMMON, **CASES[path][0]})
    assert r.status_code == 401
    assert fake.requests == []


@pytest.mark.parametrize(
    ("path", "status", "error"),
    [
        ("/v1/media/transcriptions", 402, {"code": "llm_quota", "retryable": False, "http": 502}),
        ("/v1/media/descriptions", 400, {"code": "llm_rejected", "retryable": False, "http": 502}),
        ("/v1/summaries/contact", 429, {"code": "llm_rate_limited", "retryable": True, "http": 503}),
        ("/v1/summaries/company", 500, {"code": "llm_unavailable", "retryable": True, "http": 503}),
        ("/v1/flows/compose", 503, {"code": "llm_unavailable", "retryable": True, "http": 503}),
    ],
)
def test_erro_do_gemini_vira_erro_do_contrato(api, path, status, error) -> None:
    client, app = api
    _use(app, FakeGemini(status))
    r = _signed(client, path, {**COMMON, **CASES[path][0]})
    assert r.status_code == error["http"]
    assert r.json() == {
        "code": error["code"],
        "message": r.json()["message"],
        "retryable": error["retryable"],
    }
    assert "Maria" not in r.text


def test_fluxo_com_json_invalido_duas_vezes(api) -> None:
    client, app = api
    fake = FakeGemini(text_response("talvez"), text_response("não sei"))
    _use(app, fake)
    r = _signed(client, "/v1/flows/branch", {**COMMON, **CASES["/v1/flows/branch"][0]})
    assert r.status_code == 502
    assert r.json()["code"] == "llm_invalid_output"
    assert len(fake.requests) == 2


def test_entrada_invalida_nao_ecoa_conteudo(api) -> None:
    client, app = api
    fake = FakeGemini()
    _use(app, fake)
    payload = {**COMMON, "audio_base64": "CPF 123.456.789-09 não é base64", "mime_type": "audio/ogg"}
    r = _signed(client, "/v1/media/transcriptions", payload)
    assert r.status_code == 422
    assert r.json()["code"] == "invalid_request"
    assert "123.456.789-09" not in r.text
    assert fake.requests == []
