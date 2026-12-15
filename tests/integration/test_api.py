"""API de ponta a ponta com Postgres e Qdrant reais: health, assinatura e a
ida e volta Laravel -> Python -> Laravel (Laravel simulado por um transporte
que confere a assinatura do sentido contrário)."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from kontaty_ai.api.security import signed_headers, verify
from kontaty_ai.main import create_app
from kontaty_ai.settings import get_settings
from kontaty_ai.tools.laravel import LaravelClient
from tests.unit.test_security import PHP_SCOPE_TOKEN


def _fake_laravel(request: httpx.Request) -> httpx.Response:
    reason = verify(
        {"p1": "internal-secret-0123456789"},
        request.headers.get("X-Kontaty-Key-Id"),
        request.headers.get("X-Kontaty-Timestamp"),
        request.headers.get("X-Kontaty-Signature"),
        request.method,
        request.url.raw_path.decode(),
        request.content,
        300,
    )
    if reason:
        return httpx.Response(401, json={"code": reason})
    body = json.loads(request.content)
    return httpx.Response(200, json={"ok": True, "nonce": body["nonce"], "scope": {"valid": True}})


@pytest.fixture
def client(db):
    app = create_app()
    with TestClient(app) as c:
        app.state.laravel = LaravelClient(get_settings(), transport=httpx.MockTransport(_fake_laravel))
        yield c


def _signed(client: TestClient, path: str, payload: dict, secret: str = "test-secret-0123456789"):
    body = json.dumps(payload).encode()
    headers = signed_headers("k1", secret, "POST", path, body)
    return client.post(path, content=body, headers={**headers, "Content-Type": "application/json"})


def test_health(client) -> None:
    assert client.get("/health/live").json() == {"status": "live"}
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    data = ready.json()
    assert data["checks"]["postgres"] == "ok"
    assert data["checks"]["qdrant"] == "ok"
    # Langfuse desligado nos testes: atende, mas avisa.
    assert data["status"] == "degraded"
    assert data["checks"]["observability"] == "disabled"


def test_v1_sem_assinatura_e_recusado(client) -> None:
    r = client.post("/v1/ping", json={"nonce": "x"})
    assert r.status_code == 401
    assert r.json() == {"code": "missing_signature", "message": "Assinatura recusada", "retryable": False}

    r = _signed(client, "/v1/ping", {"nonce": "x"}, secret="outro")
    assert r.json()["code"] == "invalid_signature"


def test_ida_e_volta_assinada_com_token_de_escopo(client) -> None:
    r = _signed(client, "/v1/ping", {"nonce": "n-42", "scope_token": PHP_SCOPE_TOKEN})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["nonce"] == "n-42"
    assert data["scope"] == {"valid": True, "workspace_id": 7, "turn_id": "turn-xyz"}
    assert data["laravel"]["ok"] is True


def test_erro_de_validacao_nao_ecoa_o_conteudo(client) -> None:
    r = _signed(client, "/v1/ping", {"nonce": "CPF 123.456.789-09" * 10})
    assert r.status_code == 422
    assert r.json()["retryable"] is False
    assert "123.456.789-09" not in r.text
