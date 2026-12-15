"""Normalização de texto em português usada pelos módulos puros do motor."""

import hashlib
import re
import unicodedata

_SPACES = re.compile(r"\s+")
_NOT_WORD = re.compile(r"[^\w\s]", re.UNICODE)


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def norm(text: str | None) -> str:
    """Minúsculas, sem acento, sem pontuação e com espaços simples."""
    if not text:
        return ""
    cleaned = _NOT_WORD.sub(" ", strip_accents(text).lower())
    return _SPACES.sub(" ", cleaned).strip()


def normalize_key(label: str) -> str:
    """Porte de `Lead::normalizeFieldKey`: "E-mail", "e_mail" e "email" viram "email"."""
    return re.sub(r"[^a-z0-9]+", "", strip_accents(label.strip().lower()))


def reply_hash(text: str) -> str:
    """Hash de uma resposta já enviada (para não repetir), sem caixa, acento ou pontuação."""
    return hashlib.sha256(norm(text).encode()).hexdigest()[:32]


def join_options(options: list[str]) -> str:
    """["a", "b", "c"] -> "a, b ou c"."""
    items = [o for o in options if o]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " ou " + items[-1]
