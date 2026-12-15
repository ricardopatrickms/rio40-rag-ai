"""Chamada ao Gemini pela API REST (generateContent), com httpx.

Por que REST e não o SDK google-genai: o corpo enviado é o mesmo JSON do
`GeminiService.php` (systemInstruction, contents, generationConfig com
`thinkingConfig.thinkingLevel`), campo por campo. A comparação na sombra mede
o serviço, não uma diferença de serialização do SDK, e o erro do Gemini chega
como status HTTP, que é o que a tabela do contrato mapeia. Nos testes, o
transporte do httpx é trocado por um falso (nenhuma rede).

Regras do contrato da etapa 3:
- uma linha de `usage` por chamada ao modelo (inclusive a da nova tentativa);
- saída vazia ou JSON inválido: uma nova tentativa, depois `llm_invalid_output`;
- erro do Gemini vira ServiceError sem eco do conteúdo.
"""

import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
import orjson

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.settings import Settings

log = get_logger(__name__)

DEFAULT_MAX_OUTPUT_TOKENS = 2048


def thinking_config_for(model: str, config: dict[str, Any]) -> dict[str, Any]:
    """Porte de `GeminiService::thinkingConfigFor`.

    - Gemini 2.x: `thinkingBudget` em tokens (0 desliga).
    - Gemini 3 em diante: só `thinkingLevel`. O mínimo é `minimal`, que não
      existe no gemini-3.8-flash nem na linha 4: nesses vai `low`.
    - Quem já manda nível não é mexido.
    """
    name = re.sub(r"^models/", "", model).lower()
    if re.match(r"^gemini-[12]\.", name) or "thinkingBudget" not in config:
        return config

    budget = php_int(config["thinkingBudget"])
    sem_minimal = name.startswith("gemini-3.8-flash") or name.startswith("gemini-4")

    if budget <= 0:
        level = "low" if sem_minimal else "minimal"
    elif budget <= 2048:
        level = "low"
    elif budget <= 8192:
        level = "medium"
    else:
        level = "high"

    out = {k: v for k, v in config.items() if k != "thinkingBudget"}
    # `$config + [...]` do PHP: chave já presente não é sobrescrita.
    out.setdefault("thinkingLevel", level)
    return out


def php_int(value: Any) -> int:
    """Conversão `(int)` do PHP para os casos que aparecem aqui."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int | float):
        return int(value)
    if isinstance(value, str):
        match = re.match(r"\s*[+-]?\d+", value)
        return int(match.group(0)) if match else 0
    return 0


@dataclass(frozen=True)
class ModelCall:
    """Uma chamada ao modelo, já montada pela funcionalidade.

    `contents` vem no formato do Gemini (role + parts). Com `response_schema`
    a saída é JSON (mesmo formato do `generateStructured` antigo).
    """

    system: str
    contents: list[dict[str, Any]]
    temperature: float
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    response_schema: dict[str, Any] | None = None
    # Orçamento de raciocínio de partida (convertido por thinking_config_for).
    # 0 nas chamadas curtas; o assistente usa 1024, como `generateWithTools`.
    thinking_budget: int = 0
    # `functionDeclarations` do assistente; vão em `tools` quando não vazias.
    function_declarations: list[dict[str, Any]] | None = None


@dataclass
class GenerationResult:
    text: str
    model: str
    usage: list[dict[str, Any]] = field(default_factory=list)
    data: dict[str, Any] | None = None


def usage_line(usage_metadata: dict[str, Any] | None, model: str) -> dict[str, Any]:
    """Linha de consumo do contrato: mesma conta do AiUsageRecorder do Laravel."""
    meta = usage_metadata or {}
    prompt = php_int(meta.get("promptTokenCount", 0))
    completion = php_int(meta.get("candidatesTokenCount", 0))
    total = meta.get("totalTokenCount")
    return {
        "call_id": uuid.uuid4().hex,
        "kind": "generation",
        "model": model,
        "input_tokens": prompt,
        "output_tokens": completion,
        "cached_tokens": php_int(meta.get("cachedContentTokenCount", 0)),
        "thoughts_tokens": php_int(meta.get("thoughtsTokenCount", 0)),
        "total_tokens": php_int(total) if total is not None else prompt + completion,
    }


def _first_text(response: dict[str, Any]) -> str:
    """Texto do primeiro candidato, sem as partes de raciocínio."""
    candidates = response.get("candidates") or []
    if not candidates or not isinstance(candidates[0], dict):
        return ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [
        p["text"]
        for p in parts
        if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought")
    ]
    return "".join(texts).strip()


def _error_for_status(status: int) -> ServiceError:
    if status == 402:
        return ServiceError(502, "llm_quota", "Gemini sem saldo", False)
    if status == 429:
        return ServiceError(503, "llm_rate_limited", "Gemini com limite de uso", True)
    if status >= 500:
        return ServiceError(503, "llm_unavailable", f"Gemini indisponível (HTTP {status})", True)
    # 400 e o resto dos 4xx (chave inválida, modelo inexistente): o Gemini
    # recusou o pedido, tentar de novo não muda nada.
    return ServiceError(502, "llm_rejected", f"Gemini recusou o pedido (HTTP {status})", False)


async def post_json(
    http: httpx.AsyncClient,
    settings: Settings,
    path: str,
    body: bytes,
    model: str,
    on_error: Callable[[httpx.Response], ServiceError | None] | None = None,
) -> dict[str, Any]:
    """POST ao Gemini com o mapa de erros do contrato (também usado pelo embedding).

    `on_error` deixa quem chama montar outro erro a partir da resposta (o
    embedding resume a mensagem do 400); devolvendo None vale o mapa padrão.
    """
    key = settings.gemini_api_key.get_secret_value()
    if not key:
        raise ServiceError(503, "not_configured", "GEMINI_API_KEY não configurada", False)
    started = time.perf_counter()
    try:
        response = await http.post(
            path,
            content=body,
            headers={
                "x-goog-api-key": key,
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
    except httpx.TimeoutException as exc:
        log.warning("gemini_tempo_esgotado", model=model)
        raise ServiceError(503, "llm_unavailable", "Gemini não respondeu a tempo", True) from exc
    except httpx.HTTPError as exc:
        log.warning("gemini_falha_de_rede", model=model, error_type=type(exc).__name__)
        raise ServiceError(503, "llm_unavailable", "Gemini indisponível", True) from exc

    ms = round((time.perf_counter() - started) * 1000)
    if response.status_code >= 400:
        # Só o status: o corpo do erro pode citar a entrada.
        log.warning("gemini_erro", model=model, status=response.status_code, ms=ms)
        custom = on_error(response) if on_error is not None else None
        raise custom or _error_for_status(response.status_code)
    try:
        data = response.json()
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


class GeminiClient:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        self.model = settings.gemini_model
        fallback = (settings.gemini_fallback_model or "").strip()
        self.fallback_model = fallback if fallback and fallback != self.model else ""
        self._http = httpx.AsyncClient(
            base_url=settings.gemini_base_url.rstrip("/"),
            timeout=settings.gemini_timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    def _models(self) -> list[str]:
        return [self.model, self.fallback_model] if self.fallback_model else [self.model]

    def payload(self, call: ModelCall, model: str | None = None) -> dict[str, Any]:
        """Corpo do generateContent, na mesma ordem do GeminiService.php."""
        model = model or self.model
        generation: dict[str, Any] = {
            "temperature": call.temperature,
            "maxOutputTokens": call.max_output_tokens,
        }
        if call.response_schema is not None:
            generation["responseMimeType"] = "application/json"
            generation["responseSchema"] = call.response_schema
        # Nossas chamadas são curtas: sem raciocínio no 2.x, o mínimo no 3.x.
        generation["thinkingConfig"] = thinking_config_for(
            model, {"thinkingBudget": call.thinking_budget}
        )
        body: dict[str, Any] = {}
        if call.function_declarations:
            # `$extra + [...]` do GeminiService::request: tools vem primeiro.
            body["tools"] = [{"functionDeclarations": call.function_declarations}]
        body.update(
            {
                "systemInstruction": {"parts": [{"text": call.system}]},
                "contents": call.contents,
                "generationConfig": generation,
            }
        )
        return body

    async def _post(self, body: bytes, model: str | None = None) -> dict[str, Any]:
        model = model or self.model
        return await post_json(
            self._http, self._settings, f"/models/{model}:generateContent", body, model
        )

    async def generate_raw(self, call: ModelCall) -> tuple[dict[str, Any], dict[str, Any]]:
        """Uma chamada só, sem nova tentativa: a resposta crua e a linha de `usage`.

        Usada pelo assistente (function calling), que lê as partes do
        candidato e decide sozinho o que fazer, como `generateWithTools`.
        """
        last: ServiceError | None = None
        for model in self._models():
            try:
                response = await self._post(orjson.dumps(self.payload(call, model)), model)
                if (response.get("candidates") or [{}])[0].get("finishReason") == "MAX_TOKENS":
                    log.warning("gemini_resposta_cortada", model=model, max=call.max_output_tokens)
                return response, usage_line(response.get("usageMetadata"), model)
            except ServiceError as exc:
                last = exc
                if self._should_fallback(exc, model):
                    log.warning("gemini_fallback", from_model=model, to_model=self._models()[-1], code=exc.code)
                    continue
                raise
        assert last is not None
        raise last

    def _should_fallback(self, exc: ServiceError, model: str) -> bool:
        if model == self._models()[-1]:
            return False
        # 503/429 e modelo inexistente (404 → llm_rejected): tenta o fallback.
        return bool(exc.retryable or exc.code in {"llm_rejected", "llm_unavailable", "llm_rate_limited"})

    async def generate(self, call: ModelCall) -> GenerationResult:
        result = GenerationResult(text="", model=self.model)
        last_http: ServiceError | None = None

        for model in self._models():
            body = orjson.dumps(self.payload(call, model))
            result.model = model
            try:
                for attempt in (1, 2):
                    response = await self._post(body, model)
                    result.usage.append(usage_line(response.get("usageMetadata"), model))
                    if (response.get("candidates") or [{}])[0].get("finishReason") == "MAX_TOKENS":
                        log.warning("gemini_resposta_cortada", model=model, max=call.max_output_tokens)

                    text = _first_text(response)
                    if text and call.response_schema is None:
                        result.text = text
                        return result
                    if text:
                        try:
                            decoded = orjson.loads(text)
                        except orjson.JSONDecodeError:
                            decoded = None
                        if isinstance(decoded, dict):
                            result.text = text
                            result.data = decoded
                            return result
                    log.warning("gemini_saida_invalida", model=model, attempt=attempt, empty=not text)
                raise ServiceError(502, "llm_invalid_output", "Gemini devolveu saída vazia ou inválida", False)
            except ServiceError as exc:
                last_http = exc
                if self._should_fallback(exc, model):
                    log.warning("gemini_fallback", from_model=model, to_model=self._models()[-1], code=exc.code)
                    continue
                raise

        assert last_http is not None
        raise last_http
