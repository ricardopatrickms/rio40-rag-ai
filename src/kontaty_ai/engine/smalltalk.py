"""Saudação e despedida reconhecidas por regra, sem `understand` (contrato 6, seção 1).

Só vale quando a mensagem INTEIRA é saudação (ou despedida): "oi, tudo bem?"
é saudação; "oi, quanto custa?" não é, vai para o `understand`. Sem acento,
sem caixa e sem pontuação; emojis e risadas não contam.
"""

import re

from kontaty_ai.engine.text import norm

GREETING = "greeting"
FAREWELL = "farewell"

# Frases, da mais longa para a mais curta (o casamento consome da esquerda).
_GREETING_PHRASES = [
    "bom dia",
    "boa tarde",
    "boa noite",
    "tudo bem com voce",
    "tudo bem contigo",
    "tudo bem",
    "tudo bom",
    "td bem",
    "td bom",
    "como vai voce",
    "como vai",
    "como voce esta",
    "como esta",
    "e ai",
    "eai",
    "eae",
    "oie",
    "oii",
    "oiii",
    "oi",
    "ola",
    "opa",
    "hey",
    "hello",
    "hi",
    "salve",
    "alo",
    "bao",
    "e ai beleza",
    "eai beleza",
    "oi beleza",
    "ola beleza",
    "pessoal",
    "gente",
    "querida",
    "querido",
    "amigo",
    "amiga",
    "moca",
    "moco",
    "tudo certo",
    "tudo joia",
    "bem e voce",
    "e voce",
]

_FAREWELL_PHRASES = [
    "muito obrigado",
    "muito obrigada",
    "obrigadao",
    "obrigado",
    "obrigada",
    "brigado",
    "brigada",
    "obg",
    "vlw",
    "valeu",
    "tchau tchau",
    "tchau",
    "tchauzinho",
    "ate mais",
    "ate logo",
    "ate amanha",
    "ate depois",
    "ate breve",
    "falou",
    "flw",
    "abraco",
    "abracos",
    "abs",
    "bjs",
    "beijos",
    "fica com deus",
    "fique com deus",
    "boa semana",
    "bom fim de semana",
    "bom final de semana",
    "tenha um bom dia",
    "tenha uma boa tarde",
    "tenha uma boa noite",
    "por enquanto e so",
    "e so isso",
    "era so isso",
    "so isso",
]

# Reconhecimentos ("ok", "show") NÃO são despedida sozinhos: podem ser o "sim"
# de um campo. Só contam junto de uma despedida ("ok, obrigado").
_ACKS = ["ok", "okay", "ta bom", "ta otimo", "otimo", "perfeito", "show", "combinado", "beleza", "blz"]

# Só educação: aparece junto com qualquer um dos dois.
_FILLER = {"por favor", "pf", "pfv", "a", "o", "voce", "vc", "pra", "para", "e"}

_LAUGH = re.compile(r"^(?:k{2,}|(?:ha){2,}h?|(?:he){2,}h?|(?:rs)+|kkk+)$")


def _consume(text: str, phrases: list[str]) -> tuple[bool, int]:
    """Consome o texto inteiro com as frases dadas. Devolve (tudo consumido, nº de frases)."""
    words = text.split()
    i = 0
    hits = 0
    ordered = sorted(phrases, key=lambda p: -len(p.split()))
    while i < len(words):
        for phrase in ordered:
            parts = phrase.split()
            if words[i : i + len(parts)] == parts:
                i += len(parts)
                hits += 1
                break
        else:
            if _LAUGH.match(words[i]) or words[i] in _FILLER:
                i += 1
                continue
            return False, hits
    return True, hits


def classify(text: str | None) -> str | None:
    """GREETING, FAREWELL ou None (precisa do `understand`)."""
    n = norm(text)
    if not n:
        return None
    ok, hits = _consume(n, _GREETING_PHRASES)
    if ok and hits:
        return GREETING
    ok, hits = _consume(n, _FAREWELL_PHRASES + _ACKS + _GREETING_PHRASES)
    if not ok or not hits:
        return None
    # Precisa de ao menos uma despedida de verdade ("ok" sozinho não é).
    _, farewell_hits = _consume(n, _FAREWELL_PHRASES)
    has_farewell = farewell_hits > 0 or any(
        re.search(rf"(?:^|\s){re.escape(p)}(?:\s|$)", n) for p in _FAREWELL_PHRASES
    )
    return FAREWELL if has_farewell else None


def classify_messages(texts: list[str]) -> str | None:
    """Várias mensagens: todas precisam ser do mesmo tipo (saudação ganha se misturar com despedida no início)."""
    kinds = [classify(t) for t in texts if t and t.strip()]
    if not kinds or any(k is None for k in kinds):
        return None
    if all(k == GREETING for k in kinds):
        return GREETING
    if kinds[-1] == FAREWELL:
        return FAREWELL
    return GREETING
