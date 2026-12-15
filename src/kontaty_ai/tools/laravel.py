"""Cliente do serviço para o Laravel (/internal/ai), assinado com a chave do
sentido Python -> Laravel. Etapa 1: ping e status das conversas. Etapa 6:
config do agente (GET, com o token de escopo no cabeçalho) e ferramentas de
leitura (POST /internal/ai/tools/{tool})."""

from typing import Any

import httpx
import orjson

from kontaty_ai.api.security import signed_headers
from kontaty_ai.settings import Settings


class LaravelError(Exception):
    def __init__(self, message: str, status: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


class LaravelClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        self._http = httpx.AsyncClient(
            base_url=settings.laravel_url.rstrip("/"),
            timeout=settings.laravel_timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _send(
        self, method: str, path: str, body: bytes, extra_headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        secret = self._settings.laravel_secret.get_secret_value()
        if not secret:
            raise LaravelError("LARAVEL_SECRET não configurado")
        headers = signed_headers(self._settings.laravel_key_id, secret, method, path, body)
        headers.update({"Content-Type": "application/json", "Accept": "application/json"})
        headers.update(extra_headers or {})
        try:
            response = await self._http.request(method, path, content=body, headers=headers)
        except httpx.HTTPError as exc:
            raise LaravelError(f"{type(exc).__name__}") from exc
        if response.status_code >= 400:
            code = None
            try:
                data = response.json()
                code = data.get("code") if isinstance(data, dict) else None
            except ValueError:
                pass
            raise LaravelError(f"HTTP {response.status_code}", status=response.status_code, code=code)
        return response.json()

    async def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return await self._send("POST", path, orjson.dumps(payload))

    async def agent_config(self, agent_id: int, version: int | None, scope_token: str) -> dict[str, Any]:
        """Config do agente (contrato 5, seção 1): {version, hash, config}."""
        path = f"/internal/ai/agents/{agent_id}/config" + (f"?version={version}" if version else "")
        return await self._send("GET", path, b"", {"X-Kontaty-Scope": scope_token})

    async def tool(self, name: str, scope_token: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Ferramenta de leitura (contrato 6, seção 6)."""
        return await self.post(f"/internal/ai/tools/{name}", {"scope_token": scope_token, "args": args or {}})

    async def ping(self, nonce: str, scope_token: str | None = None) -> dict[str, Any]:
        return await self.post("/internal/ai/ping", {"nonce": nonce, "scope_token": scope_token})

    async def thread_status(self, threads: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """thread_id -> {exists, open}. Erro sobe: quem chama não apaga nada."""
        result: dict[str, dict[str, Any]] = {}
        for i in range(0, len(threads), 500):
            data = await self.post("/internal/ai/threads/status", {"threads": threads[i : i + 500]})
            for item in data.get("threads", []):
                result[item["thread_id"]] = item
        return result
