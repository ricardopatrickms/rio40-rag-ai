"""Gemini falso para os testes (geração e embeddings): responde da fila, guarda cada requisição.

Nada sai para a rede: o GeminiClient recebe um httpx.MockTransport.
"""

import hashlib
import json
import math
import re
from typing import Any

import httpx

from kontaty_ai.llm.gemini import GeminiClient
from kontaty_ai.rag.embeddings import GeminiEmbedder
from kontaty_ai.settings import Settings, get_settings

USAGE = {
    "promptTokenCount": 120,
    "candidatesTokenCount": 30,
    "cachedContentTokenCount": 8,
    "thoughtsTokenCount": 5,
    "totalTokenCount": 155,
}


def text_response(text: str, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": USAGE if usage is None else usage,
    }


class FakeGemini:
    """Cada item da fila: dict (200 com esse JSON), int (status de erro) ou exceção do httpx."""

    def __init__(self, *responses: Any) -> None:
        self.queue = list(responses)
        self.requests: list[httpx.Request] = []

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.queue.pop(0) if self.queue else text_response("ok")
        if isinstance(item, Exception):
            raise item
        if isinstance(item, int):
            return httpx.Response(
                item, json={"error": {"code": item, "message": "eco: Maria CPF 123.456.789-09"}}
            )
        return httpx.Response(200, json=item)

    def client(self, settings: Settings | None = None) -> GeminiClient:
        return GeminiClient(settings or get_settings(), transport=httpx.MockTransport(self.handler))


# Embeddings ------------------------------------------------------------------

# Palavras dos prefixos do gemini-embedding-2: ficam fora do vetor falso, senão
# todo texto se pareceria com todo texto.
_PREFIX_WORDS = {"title", "text", "task", "search", "result", "query"}


def fake_vector(text: str, dims: int = 768) -> list[float]:
    """Vetor determinístico de saco de palavras: textos parecidos, vetores parecidos."""
    vector = [0.0] * dims
    for word in re.findall(r"\w+", text.lower()):
        if word in _PREFIX_WORDS:
            continue
        vector[int(hashlib.sha256(word.encode()).hexdigest(), 16) % dims] += 1.0
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        vector[0] = 1.0
        return vector
    return [v / norm for v in vector]


def fake_tokens(text: str) -> int:
    return len(re.findall(r"\w+", text))


class FakeEmbeddings:
    """batchEmbedContents falso: vetores determinísticos e consumo por lote.

    A fila troca a resposta da próxima chamada: int (status de erro), exceção
    do httpx ou dict (200 com esse JSON). Fila vazia: resposta normal.
    """

    def __init__(self, *responses: Any) -> None:
        self.queue = list(responses)
        self.requests: list[httpx.Request] = []

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]

    @property
    def texts(self) -> list[str]:
        return [req["content"]["parts"][0]["text"] for body in self.bodies for req in body["requests"]]

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.queue:
            item = self.queue.pop(0)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, int):
                texts = [r["content"]["parts"][0]["text"] for r in json.loads(request.content)["requests"]]
                # Eco do texto enviado, como o Gemini às vezes faz no 400.
                return httpx.Response(
                    item,
                    json={
                        "error": {
                            "code": item,
                            "status": "INVALID_ARGUMENT" if item == 400 else "ERROR",
                            "message": f"Invalid value at requests[0]: {texts[0][:80]}",
                        }
                    },
                )
            return httpx.Response(200, json=item)
        body = json.loads(request.content)
        texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
        dims = body["requests"][0].get("outputDimensionality", 768)
        return httpx.Response(
            200,
            json={
                "embeddings": [{"values": fake_vector(t, dims)} for t in texts],
                "usageMetadata": {"promptTokenCount": sum(fake_tokens(t) for t in texts)},
            },
        )

    def client(self, settings: Settings | None = None) -> GeminiEmbedder:
        return GeminiEmbedder(settings or get_settings(), transport=httpx.MockTransport(self.handler))
