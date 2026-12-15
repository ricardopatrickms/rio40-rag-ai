"""Embeddings do Gemini (`batchEmbedContents`), com httpx.

Regras do contrato da etapa 4:
- modelo `gemini-embedding-2`, 768 dimensões (`outputDimensionality`);
- sem `taskType`: o papel vai no próprio texto, com os prefixos abaixo;
- até 100 textos por chamada, uma linha de `usage` (kind `embedding`) por lote,
  com o `promptTokenCount` real;
- erros com o mesmo mapa da etapa 3. No 400, a mensagem do Gemini sai
  resumida e nunca com o texto do material.
"""

import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
import orjson

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.llm.gemini import php_int, post_json
from kontaty_ai.observability.logging import get_logger
from kontaty_ai.observability.masking import mask_text
from kontaty_ai.settings import Settings

log = get_logger(__name__)

BATCH_MAX = 100
# Pedaços de texto da entrada com este tamanho que aparecerem na mensagem de
# erro do Gemini fazem a mensagem ser descartada (só o código fica).
_ECHO_WINDOW = 20
_ERROR_MESSAGE_MAX = 120
_QUOTED = re.compile(r"\"[^\"]*\"|'[^']*'|«[^»]*»|“[^”]*”")


def document_text(title: str, text: str) -> str:
    """Prefixo de documento do gemini-embedding-2 (igual para todos os materiais)."""
    return f"title: {title} | text: {text}"


def query_text(query: str) -> str:
    """Prefixo de consulta do gemini-embedding-2."""
    return f"task: search result | query: {query}"


def embedding_usage_line(prompt_tokens: int, model: str) -> dict[str, Any]:
    return {
        "call_id": uuid.uuid4().hex,
        "kind": "embedding",
        "model": model,
        "input_tokens": prompt_tokens,
        "output_tokens": 0,
        "cached_tokens": 0,
        "thoughts_tokens": 0,
        "total_tokens": prompt_tokens,
    }


@dataclass
class EmbeddingResult:
    vectors: list[list[float]] = field(default_factory=list)
    usage: list[dict[str, Any]] = field(default_factory=list)


def _echoes(message: str, texts: list[str]) -> bool:
    """A mensagem repete algum trecho da entrada (texto inteiro ou 20 caracteres seguidos)?"""
    if not message:
        return False
    lowered = message.lower()
    if any(len(t.strip()) >= 4 and t.strip().lower() in lowered for t in texts):
        return True
    windows = {lowered[i : i + _ECHO_WINDOW] for i in range(max(len(lowered) - _ECHO_WINDOW + 1, 0))}
    return any(w in t.lower() for t in texts for w in windows)


def summarize_rejection(response: httpx.Response, texts: list[str]) -> str:
    """Mensagem curta de um 400 do Gemini, sem nada do que foi enviado.

    Tira os trechos entre aspas e corta em 120 caracteres; se ainda assim
    algum pedaço da entrada aparecer, fica só o status do Gemini. Por fim,
    passa pela máscara de dado pessoal.
    """
    try:
        error = response.json().get("error") or {}
    except (ValueError, AttributeError):
        error = {}
    status = str(error.get("status") or f"HTTP {response.status_code}")[:40]
    message = error.get("message") if isinstance(error.get("message"), str) else ""
    message = _QUOTED.sub("…", message).strip()[:_ERROR_MESSAGE_MAX]
    if _echoes(message, texts):
        message = ""
    message = mask_text(message)
    return f"Gemini recusou o embedding ({status}{': ' + message if message else ''})"


class GeminiEmbedder:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        self.model = settings.embedding_model
        self.dimensions = settings.embedding_dimensions
        self._http = httpx.AsyncClient(
            base_url=settings.gemini_base_url.rstrip("/"),
            timeout=settings.gemini_timeout,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    def payload(self, texts: list[str]) -> dict[str, Any]:
        return {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t}]},
                    "outputDimensionality": self.dimensions,
                }
                for t in texts
            ]
        }

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        """Embeddings na ordem dos textos, em lotes de até 100."""
        result = EmbeddingResult()
        for start in range(0, len(texts), BATCH_MAX):
            batch = texts[start : start + BATCH_MAX]
            vectors, tokens = await self._embed_batch(batch)
            result.vectors.extend(vectors)
            result.usage.append(embedding_usage_line(tokens, self.model))
        return result

    async def _embed_batch(self, batch: list[str]) -> tuple[list[list[float]], int]:
        def on_error(response: httpx.Response) -> ServiceError | None:
            if response.status_code == 400:
                return ServiceError(502, "llm_rejected", summarize_rejection(response, batch), False)
            return None

        data = await post_json(
            self._http,
            self._settings,
            f"/models/{self.model}:batchEmbedContents",
            orjson.dumps(self.payload(batch)),
            self.model,
            on_error=on_error,
        )
        embeddings = data.get("embeddings")
        vectors: list[list[float]] = []
        if isinstance(embeddings, list):
            for item in embeddings:
                values = item.get("values") if isinstance(item, dict) else None
                if isinstance(values, list) and len(values) == self.dimensions:
                    vectors.append([float(v) for v in values])
        if len(vectors) != len(batch):
            log.warning(
                "embedding_saida_invalida",
                model=self.model,
                expected=len(batch),
                received=len(embeddings) if isinstance(embeddings, list) else 0,
            )
            raise ServiceError(502, "llm_invalid_output", "Gemini devolveu embeddings inválidos", False)

        meta = data.get("usageMetadata") or {}
        if "promptTokenCount" in meta:
            tokens = php_int(meta["promptTokenCount"])
        else:
            # O contrato conta o real; sem contagem na resposta, estima (4
            # caracteres por token) para o consumo não sumir, e avisa.
            tokens = sum(math.ceil(len(t) / 4) for t in batch)
            log.warning("embedding_sem_contagem", model=self.model, estimated_tokens=tokens)
        return vectors, tokens
