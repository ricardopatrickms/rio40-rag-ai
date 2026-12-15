"""POST /v1/ping: prova de ida e volta assinada (critério da etapa 1).

Laravel -> Python (assinado, confere o token de escopo) -> Laravel
(/internal/ai/ping, assinado com a outra chave) -> resposta com as duas
pontas. É o que `php artisan ai:ping` chama.
"""

import time
from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from kontaty_ai.api.security import verify_scope_token
from kontaty_ai.tools.laravel import LaravelError

router = APIRouter()


class PingRequest(BaseModel):
    nonce: str = Field(max_length=64)
    scope_token: str | None = Field(default=None, max_length=4096)
    callback: bool = True


@router.post("/ping")
async def ping(body: PingRequest, request: Request) -> dict[str, Any]:
    scope = None
    if body.scope_token:
        claims = verify_scope_token(body.scope_token)
        scope = {"valid": True, "workspace_id": claims.get("workspace_id"), "turn_id": claims.get("turn_id")}

    laravel: dict[str, Any] | None = None
    if body.callback:
        started = time.perf_counter()
        try:
            answer = await request.app.state.laravel.ping(body.nonce, body.scope_token)
            laravel = {
                "ok": bool(answer.get("ok")) and answer.get("nonce") == body.nonce,
                "scope": answer.get("scope"),
                "ms": round((time.perf_counter() - started) * 1000),
            }
        except LaravelError as exc:
            laravel = {"ok": False, "error": str(exc)}

    return {"ok": True, "service": "kontaty-ai", "nonce": body.nonce, "scope": scope, "laravel": laravel}
