"""Montagem do contexto do turno: o que entra no prompt e por quê. Código puro,
fora o cache de vetores das orientações.

Regras, iguais para qualquer empresa e agente:
- o que é fixo (identidade, tom, regras) vai sempre;
- orientações do roteiro vão só nos momentos em que valem;
- o que a busca traz se divide em dois canais, cada um com sua nota mínima,
  sua margem em relação ao melhor do próprio canal e seu teto:
  - conhecimento: materiais da empresa (fatos);
  - orientação: treinamentos da equipe e orientações de assunto (`duvida`)
    do roteiro (como agir).
  Assim um exemplo de conduta muito parecido com a pergunta não tira do
  prompt o fato que responde a ela. Pode não entrar nada;
- trecho repetido entre blocos entra uma vez só;
- o histórico entra do mais novo para o mais antigo, até o teto.
"""

import hashlib
import math
import re
from collections import OrderedDict
from typing import Any

from kontaty_ai.engine.text import norm
from kontaty_ai.rag.embeddings import GeminiEmbedder, document_text

# Calibrados no conjunto de avaliação do RAG (gemini-embedding-2, pedaços de 500), 05/12/2026:
# nota mínima 0,66 e margem 0,05 cortam 2/3 dos materiais errados e perdem 1
# material certo em 29. Mudou o modelo de embedding, recalibrar.
MIN_SCORE = 0.66
REL_DELTA = 0.05
CANDIDATES_K = 8
POOL_MAX_ITEMS = 4
POOL_MAX_CHARS = 2000
GUIDANCE_MAX_ITEMS = 2
GUIDANCE_MAX_CHARS = 1000
# Treinamento é curto, escrito pela equipe e vai no máximo GUIDANCE_MAX_ITEMS:
# o corte "longe do melhor" é mais largo que o do conhecimento. Sem isso, um
# treinamento novo sobre um assunto que já tinha outro nunca chegava ao modelo.
GUIDANCE_DELTA_FACTOR = 3
# Busca complementar (sem conhecimento na primeira): margem mais larga e mais candidatos.
COMPLEMENT_DELTA_FACTOR = 2
COMPLEMENT_CANDIDATES_FACTOR = 2
# Categoria dos materiais criados pelo treino do agente (Laravel `AgentTrainer::CATEGORY`).
TRAINING_CATEGORY = "Treinamento"

# Rótulo da consulta com as palavras do próprio cliente (engine/graph.py).
ORIGINAL = "original"

KNOWLEDGE = "conhecimento"
GUIDANCE = "orientacao"
HISTORY_MAX_MESSAGES = 8
HISTORY_MAX_CHARS = 1600
DUPLICATE_OVERLAP = 0.8
_CACHE_MAX = 4000

_vectors: OrderedDict[str, list[float]] = OrderedDict()


def policy(knowledge: dict[str, Any]) -> dict[str, Any]:
    """Limites do turno; o Laravel pode mandar outros em `knowledge`."""

    def num(key: str, default: float, lo: float, hi: float) -> float:
        try:
            value = float(knowledge.get(key) if knowledge.get(key) is not None else default)
        except (TypeError, ValueError):
            value = default
        return max(lo, min(value, hi))

    min_score = num("min_score", MIN_SCORE, 0.0, 1.0)
    return {
        "min_score": min_score if min_score > 0 else MIN_SCORE,
        "rel_delta": num("rel_delta", REL_DELTA, 0.0, 1.0),
        "candidates": int(num("candidates", CANDIDATES_K, 1, 20)),
        "max_items": int(num("max_items", POOL_MAX_ITEMS, 1, 20)),
        "max_chars": int(num("max_chars", POOL_MAX_CHARS, 200, 20_000)),
        "guidance_max_items": int(num("guidance_max_items", GUIDANCE_MAX_ITEMS, 0, 10)),
        "guidance_max_chars": int(num("guidance_max_chars", GUIDANCE_MAX_CHARS, 0, 10_000)),
    }


def channel(candidate: dict[str, Any]) -> str:
    """Orientação = como agir (treinamento da equipe, orientação de assunto do
    roteiro). Conhecimento = fatos (os demais materiais). Pela origem, nunca
    pelo texto: um material não vira orientação por escrever como ordem."""
    if candidate.get("kind") == "guidance":
        return GUIDANCE
    chunk = candidate.get("chunk") or {}
    return GUIDANCE if str(chunk.get("category") or "").strip() == TRAINING_CATEGORY else KNOWLEDGE


def fuse(found: list[tuple[str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    """Junta os pedaços achados por várias consultas: cada pedaço uma vez.

    Conhecimento fica com a maior nota entre as consultas. Treinamento é
    indexado pela fala do cliente (o trecho entre « »): a nota que vale é a da
    consulta `original` (as palavras do cliente), não a da pergunta reescrita
    para buscar fatos. Cada pedaço leva `query` (a consulta da nota) e
    `scores` (a nota em cada consulta).
    """
    per: dict[tuple[int, int], dict[str, Any]] = {}
    for label, chunks in found:
        for c in chunks:
            key = (int(c["material_id"]), int(c.get("chunk_id", 0)))
            item = per.setdefault(key, {**c, "scores": {}})
            item["scores"][label] = max(float(c["score"]), item["scores"].get(label, 0.0))
    out = []
    for item in per.values():
        scores = item["scores"]
        if str(item.get("category") or "").strip() == TRAINING_CATEGORY and ORIGINAL in scores:
            label = ORIGINAL
        else:
            label = max(scores, key=lambda lb: scores[lb])
        out.append({**item, "score": scores[label], "query": label})
    return sorted(out, key=lambda c: -float(c["score"]))


def select_channels(
    candidates: list[dict[str, Any]], fixed_texts: list[str], limits: dict[str, Any], delta_factor: float = 1
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Seleção por canal: primeiro o conhecimento, depois a orientação (que
    não pode repetir o que o conhecimento já trouxe). Cada item sai com `channel`."""
    included: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    seen = list(fixed_texts)
    for name, items_key, chars_key in (
        (KNOWLEDGE, "max_items", "max_chars"),
        (GUIDANCE, "guidance_max_items", "guidance_max_chars"),
    ):
        pool = [{**c, "channel": name} for c in candidates if channel(c) == name]
        if limits[items_key] <= 0 or limits[chars_key] <= 0:
            discarded += [{**c, "reason": "canal_desligado"} for c in pool]
            continue
        lim = {
            "min_score": limits["min_score"],
            "rel_delta": limits["rel_delta"]
            * delta_factor
            * (GUIDANCE_DELTA_FACTOR if name == GUIDANCE else 1),
            "max_items": limits[items_key],
            "max_chars": limits[chars_key],
        }
        inc, dis = select_pool(pool, seen, lim)
        included += inc
        discarded += dis
        seen += [c["text"] for c in inc]
    return included, discarded


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}|{text}".encode()).hexdigest()


async def unit_vectors(
    embedder: GeminiEmbedder, units: list[dict[str, Any]]
) -> tuple[dict[str, list[float]], list[dict[str, Any]]]:
    """Vetor de cada orientação de assunto, com cache em memória por texto.

    Só o que ainda não foi visto por este processo gera embedding; depois do
    primeiro turno de um agente, não custa nada.
    """
    out: dict[str, list[float]] = {}
    missing: list[dict[str, Any]] = []
    for u in units:
        k = _key(embedder.model, u["text"])
        if k in _vectors:
            _vectors.move_to_end(k)
            out[u["id"]] = _vectors[k]
        else:
            missing.append(u)
    usage: list[dict[str, Any]] = []
    if missing:
        result = await embedder.embed(
            [document_text(u.get("heading") or "orientação", u["text"]) for u in missing]
        )
        usage = list(result.usage)
        for u, vector in zip(missing, result.vectors, strict=False):
            k = _key(embedder.model, u["text"])
            _vectors[k] = vector
            out[u["id"]] = vector
        while len(_vectors) > _CACHE_MAX:
            _vectors.popitem(last=False)
    return out, usage


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", norm(text))}


def is_duplicate(text: str, seen: list[set[str]]) -> bool:
    """Trecho quase todo contido em algo que já vai no prompt."""
    words = _words(text)
    if len(words) < 4:
        return False
    return any(len(words & other) / len(words) >= DUPLICATE_OVERLAP for other in seen if other)


def select_pool(
    candidates: list[dict[str, Any]], fixed_texts: list[str], limits: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Escolhe, entre materiais e orientações de assunto, o que entra.

    `candidates`: {kind: "material" | "guidance", ref, text, score, ...}.
    Devolve (incluídos, descartados); cada descartado leva o motivo.
    """
    ranked = sorted(candidates, key=lambda c: -float(c.get("score") or 0.0))
    top = float(ranked[0].get("score") or 0.0) if ranked else 0.0
    seen = [_words(t) for t in fixed_texts if t]
    included: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    chars = 0
    for c in ranked:
        score = float(c.get("score") or 0.0)
        text = str(c.get("text") or "")
        reason = None
        if score < limits["min_score"]:
            reason = "abaixo_da_nota_minima"
        elif score < top - limits["rel_delta"]:
            reason = "longe_do_melhor"
        elif is_duplicate(text, seen):
            reason = "repetido"
        elif len(included) >= limits["max_items"]:
            reason = "limite_de_itens"
        elif chars + len(text) > limits["max_chars"] and included:
            reason = "limite_de_tamanho"
        if reason:
            discarded.append({**c, "reason": reason})
            continue
        if chars + len(text) > limits["max_chars"]:
            text = text[: limits["max_chars"]]
            c = {**c, "text": text, "truncated": True}
        included.append(c)
        chars += len(text)
        seen.append(_words(text))
    return included, discarded


def select_history(history: list[dict[str, Any]], messages: list[str]) -> tuple[list[tuple[str, str]], int]:
    """Mensagens novas sempre; as anteriores da mais nova para a mais antiga,
    até o teto de quantidade e de caracteres. Devolve (itens, quantas ficaram de fora)."""
    roles = {"user": "cliente", "assistant": "atendente", "human": "atendente humano"}
    new = [("cliente (nova)", t.strip()) for t in messages if t and t.strip()]
    used = sum(len(t) for _, t in new)
    prior: list[tuple[str, str]] = []
    candidates = [
        (roles.get(str(m.get("role")), "cliente"), str(m.get("text") or "").strip())
        for m in history
        if str(m.get("text") or "").strip()
    ]
    for who, text in reversed(candidates):
        if len(prior) + len(new) >= HISTORY_MAX_MESSAGES:
            break
        # A última fala do atendente entra sempre: é a pergunta que o cliente está respondendo.
        if prior and used + len(text) > HISTORY_MAX_CHARS:
            break
        prior.append((who, text))
        used += len(text)
    prior.reverse()
    return prior + new, len(candidates) - len(prior)
