"""Tipos comuns às funcionalidades."""

from dataclasses import dataclass, field
from typing import Any

from kontaty_ai.llm.gemini import ModelCall


@dataclass(frozen=True)
class Prepared:
    call: ModelCall
    # O que vai para o Langfuse como entrada: nunca bytes de mídia.
    trace_input: Any
    # Nomes trocados por [NOME] no trace (além dos padrões da máscara).
    known_names: tuple[str, ...] = field(default=())


def text_message(text: str, role: str = "user") -> dict[str, Any]:
    """Mensagem no formato do Gemini (`GeminiService::call`)."""
    return {"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]}


def php_truthy(value: str | None) -> bool:
    """Texto "verdadeiro" no PHP: nem nulo, nem vazio, nem "0"."""
    return value is not None and value not in ("", "0")


# `trim()` do PHP: só estes caracteres (o `strip()` do Python tira mais).
PHP_TRIM_CHARS = " \t\n\r\0\x0b"


def php_trim(value: str) -> str:
    return value.strip(PHP_TRIM_CHARS)
