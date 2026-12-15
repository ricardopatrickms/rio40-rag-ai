"""Assinatura HMAC entre o Laravel e este serviço, e o token de escopo.

Texto assinado (igual ao RequestSignature.php do Laravel), uma linha cada:
método, caminho com a query, timestamp em segundos, SHA-256 do corpo em hex.
O vetor fixo em tests/unit/test_security.py é o mesmo do teste do Laravel.
"""

import hashlib
import hmac
import time
from typing import Any

import jwt
from fastapi import Request

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.settings import get_settings

HEADER_KEY_ID = "X-Kontaty-Key-Id"
HEADER_TIMESTAMP = "X-Kontaty-Timestamp"
HEADER_SIGNATURE = "X-Kontaty-Signature"

SCOPE_ISSUER = "kontaty-api"
SCOPE_AUDIENCE = "kontaty-ai"


def canonical(method: str, path_with_query: str, timestamp: int, body: bytes) -> str:
    return f"{method.upper()}\n{path_with_query}\n{timestamp}\n{hashlib.sha256(body).hexdigest()}"


def sign(secret: str, method: str, path_with_query: str, timestamp: int, body: bytes) -> str:
    message = canonical(method, path_with_query, timestamp, body).encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def signed_headers(
    key_id: str, secret: str, method: str, path_with_query: str, body: bytes, timestamp: int | None = None
) -> dict[str, str]:
    ts = int(time.time()) if timestamp is None else timestamp
    return {
        HEADER_KEY_ID: key_id,
        HEADER_TIMESTAMP: str(ts),
        HEADER_SIGNATURE: sign(secret, method, path_with_query, ts, body),
    }


def verify(
    keys: dict[str, str],
    key_id: str | None,
    timestamp: str | None,
    signature: str | None,
    method: str,
    path_with_query: str,
    body: bytes,
    window: int,
    now: int | None = None,
) -> str | None:
    """Motivo da recusa, ou None se a assinatura vale."""
    if not key_id or not timestamp or not signature:
        return "missing_signature"
    secret = keys.get(key_id)
    if not secret:
        return "unknown_key"
    if (
        not timestamp.isdigit()
        or abs((now if now is not None else int(time.time())) - int(timestamp)) > window
    ):
        return "expired_signature"
    expected = sign(secret, method, path_with_query, int(timestamp), body)
    return None if hmac.compare_digest(expected, signature.lower()) else "invalid_signature"


async def require_signature(request: Request) -> None:
    """Dependência do FastAPI para todas as rotas /v1."""
    settings = get_settings()
    keys = settings.incoming_keys
    if not keys:
        # Sem chave configurada o serviço não atende nada: falhar fechado.
        raise ServiceError(503, "not_configured", "Chaves de assinatura não configuradas", False)

    path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    reason = verify(
        keys,
        request.headers.get(HEADER_KEY_ID),
        request.headers.get(HEADER_TIMESTAMP),
        request.headers.get(HEADER_SIGNATURE),
        request.method,
        path,
        await request.body(),
        settings.signature_window,
    )
    if reason:
        raise ServiceError(401, reason, "Assinatura recusada", False)


def verify_scope_token(token: str) -> dict[str, Any]:
    """Confere o token de escopo emitido pelo Laravel (ScopeToken.php).

    O algoritmo é fixo em HS256: o cabeçalho recebido nunca escolhe.
    """
    secret = get_settings().ai_scope_secret.get_secret_value()
    if len(secret) < 32:
        raise ServiceError(503, "not_configured", "AI_SCOPE_SECRET ausente ou curto", False)
    try:
        return jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            audience=SCOPE_AUDIENCE,
            issuer=SCOPE_ISSUER,
            options={"require": ["exp", "iat", "iss", "aud"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise ServiceError(401, "scope_token_expired", "Token de escopo vencido", False) from exc
    except jwt.PyJWTError as exc:
        raise ServiceError(401, "scope_token_invalid", "Token de escopo inválido", False) from exc
