"""Mascaramento de dado pessoal antes de qualquer coisa sair do processo (seção 14.6).

Duas camadas no Langfuse (V11):
- `mask_data`: o hook `mask` do SDK, roda quando o dado vira atributo do span.
  Vê o valor original (dict, lista, texto), então acha nomes com acento.
- `mask_otel_spans`: roda no exportador, depois de tudo, sobre todos os
  atributos de todos os spans, inclusive de integrações (LangChain/LangGraph).
  Se ela lançar exceção o SDK descarta o lote inteiro: nunca sai cru.

Nomes do lead e do perfil do WhatsApp entram por `known_names` (contexto do
turno), porque nenhum padrão reconhece "Maria" como dado pessoal.
"""

import contextvars
import json
import re
from collections.abc import Iterable
from typing import Any

# Ordem importa: o que é mais específico primeiro (link antes de e-mail, CNPJ
# antes de CPF, cartão antes de telefone).
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CNPJ = re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")
_CPF = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_CEP = re.compile(r"\b\d{5}-\d{3}\b|\bCEP:?\s*\d{8}\b", re.IGNORECASE)
_PHONE = re.compile(
    r"(?<![\w])(?:\+?55[\s.-]?)?(?:\(?\d{2}\)?[\s.-]?)?9?\d{4}[\s.-]?\d{4}(?![\w])"
    r"|\+\d{10,15}\b"
)
_ADDRESS = re.compile(
    r"\b(?:rua|r\.|avenida|av\.?|alameda|al\.|travessa|tv\.|estrada|rodovia|praça|pça\.?)"
    r"\s+[^\n,;]{2,60}?,?\s*(?:n[º°o.]?\s*)?\d{1,6}\b",
    re.IGNORECASE,
)

_known_names: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("known_names", default=())


def set_known_names(names: Iterable[str | None]) -> contextvars.Token[tuple[str, ...]]:
    """Nomes do turno em curso (lead, perfil do WhatsApp). Partes com 3+ letras."""
    parts: set[str] = set()
    for name in names:
        for part in re.split(r"\s+", (name or "").strip()):
            if len(part) >= 3:
                parts.add(part)
    return _known_names.set(tuple(sorted(parts, key=len, reverse=True)))


def reset_known_names(token: contextvars.Token[tuple[str, ...]]) -> None:
    _known_names.reset(token)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    return "[CARTAO]" if 13 <= len(digits) <= 19 and _luhn(digits) else match.group(0)


def mask_text(text: str, names: Iterable[str] | None = None) -> str:
    out = _URL.sub("[LINK]", text)
    out = _EMAIL.sub("[EMAIL]", out)
    out = _CNPJ.sub("[CNPJ]", out)
    out = _CPF.sub("[CPF]", out)
    out = _CARD.sub(_card, out)
    out = _CEP.sub("[CEP]", out)
    out = _ADDRESS.sub("[ENDERECO]", out)
    out = _PHONE.sub("[TELEFONE]", out)
    for name in names if names is not None else _known_names.get():
        out = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "[NOME]", out, flags=re.IGNORECASE)
    return out


def mask_value(value: Any, sensitive_keys: frozenset[str] = frozenset()) -> Any:
    """Mascara recursivamente. Chave marcada sensível vira [CAMPO:<chave>]."""
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, dict):
        return {
            k: f"[CAMPO:{k}]" if k in sensitive_keys else mask_value(v, sensitive_keys)
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [mask_value(v, sensitive_keys) for v in value]
    return value


def mask_data(*, data: Any, **_: Any) -> Any:
    """Hook `mask` do Langfuse (primeira camada)."""
    return mask_value(data)


def _mask_attribute(value: Any) -> Any:
    if isinstance(value, str):
        # Atributos de metadata/input/output chegam como JSON em texto (V11):
        # abrir, mascarar por campo e fechar de novo, para o texto escapado
        # (é) não esconder um nome do padrão.
        stripped = value.strip()
        if stripped[:1] in ("{", "[", '"'):
            try:
                return json.dumps(mask_value(json.loads(value)), ensure_ascii=False)
            except ValueError:
                pass
        return mask_text(value)
    if isinstance(value, list | tuple):
        return [_mask_attribute(v) for v in value]
    return value


def mask_otel_spans(*, params: Any) -> Any:
    """Hook `mask_otel_spans` do Langfuse (segunda camada, no exportador)."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    patches = {}
    for identifier, span in params.spans.items():
        replacements = {}
        for key, value in (span.attributes or {}).items():
            masked = _mask_attribute(value)
            if masked != value:
                replacements[key] = masked
        if replacements:
            patches[identifier] = OtelSpanPatch(set_attributes=replacements)
    return MaskOtelSpansResult(span_patches=patches)
