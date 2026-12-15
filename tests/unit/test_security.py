import pytest

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.api.security import sign, verify, verify_scope_token
from kontaty_ai.settings import parse_keys

# Mesmo vetor do AiGatewayTest do Laravel: se um lado mudar o texto assinado,
# os dois builds quebram.
SHARED_VECTOR = "55ee41047f623f3b31723932d5bdf5f357e71ca0f1c741810fc7dbe014eca6f4"

# Emitido pelo ScopeToken.php (segredo "s" * 40, iat 1765000000, exp em 2125).
PHP_SCOPE_TOKEN = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJrb250YXR5LWFwaSIsImF1ZCI6ImtvbnRhdHktYWkiLCJpYXQiOjE3"
    "NjUwMDAwMDAsImV4cCI6NDkxODYwMDAwMCwid29ya3NwYWNlX2lkIjo3LCJhZ2VudF9pZCI6NCwiY29udGFjdF9pZCI6OTksInR1"
    "cm5faWQiOiJ0dXJuLXh5eiIsInRvb2xzIjpbImNvbnN1bHRhcl9ob3JhcmlvcyJdLCJtb2RlIjoibGl2ZSJ9._XCG1Z6PGbwP0UiB"
    "fcWezNEGQF2WvCeGMAfYr6YdRcg"
)


def test_assinatura_bate_com_o_vetor_do_laravel() -> None:
    assert sign("test-secret-0123456789", "POST", "/v1/ping", 1765000000, b'{"nonce":"abc"}') == SHARED_VECTOR


def test_verificacao_recusa_corpo_chave_e_horario() -> None:
    keys = {"k1": "segredo"}
    sig = sign("segredo", "POST", "/x", 1000, b"a")
    assert verify(keys, "k1", "1000", sig, "POST", "/x", b"a", 300, now=1100) is None
    assert verify(keys, "k1", "1000", sig, "POST", "/x", b"b", 300, now=1100) == "invalid_signature"
    assert verify(keys, "k2", "1000", sig, "POST", "/x", b"a", 300, now=1100) == "unknown_key"
    assert verify(keys, "k1", "1000", sig, "POST", "/x", b"a", 300, now=1400) == "expired_signature"
    assert verify(keys, "k1", "1000", sig, "GET", "/x", b"a", 300, now=1100) == "invalid_signature"
    assert verify(keys, None, None, None, "POST", "/x", b"a", 300) == "missing_signature"


def test_token_de_escopo_emitido_pelo_laravel_e_aceito() -> None:
    claims = verify_scope_token(PHP_SCOPE_TOKEN)
    assert claims["workspace_id"] == 7
    assert claims["turn_id"] == "turn-xyz"
    assert claims["tools"] == ["consultar_horarios"]


def test_token_de_escopo_adulterado_e_recusado() -> None:
    header, payload, signature = PHP_SCOPE_TOKEN.split(".")
    with pytest.raises(ServiceError) as exc:
        verify_scope_token(f"{header}.{payload}x.{signature}")
    assert exc.value.code == "scope_token_invalid"


def test_token_com_algoritmo_none_e_recusado() -> None:
    import base64

    header = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b"=").decode()
    payload = PHP_SCOPE_TOKEN.split(".")[1]
    with pytest.raises(ServiceError):
        verify_scope_token(f"{header}.{payload}.")


def test_chaves_no_mesmo_formato_do_laravel() -> None:
    assert parse_keys("k1:a, k2:b:c,,x:") == {"k1": "a", "k2": "b:c"}
