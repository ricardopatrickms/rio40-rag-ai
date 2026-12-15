"""Blocos de contexto do agente: o roteiro e o perfil da empresa divididos em
unidades com tipo e momento de uso. Código puro (sem IA, sem rede).

O cliente escreve texto livre. A divisão é nossa e automática: o texto vira
unidades numeradas (uma por linha não vazia; o título de seção acompanha as
linhas dele), um modelo só CLASSIFICA cada unidade (rota
`/v1/agents/context-blocks`, uma vez por versão do texto) e o motor escolhe,
a cada turno, as unidades que o momento da conversa pede. O texto do cliente
nunca é reescrito nem resumido.

Tipos:
- identidade, tom, regra: vão em toda resposta;
- orientacao: vai só nos momentos de `when`.

Momentos (`when`), genéricos para qualquer negócio:
- abertura: primeira resposta da conversa;
- conducao: conduzir a conversa, descobrir a necessidade, qualificar, pedir dados;
- agendamento: marcar, horários, convite, confirmação de horário;
- duvida: fatos e respostas (produto, preço, políticas, objeções). Entra por
  semelhança com o que o cliente perguntou, junto com os materiais;
- transferencia: passar para uma pessoa;
- encerramento: despedida e pós-conclusão.
"""

import re
from dataclasses import dataclass
from typing import Any

ALWAYS_KINDS = ("identidade", "tom", "regra")
KINDS = (*ALWAYS_KINDS, "orientacao")
MOMENTS = ("abertura", "conducao", "agendamento", "duvida", "transferencia", "encerramento")
TOPICAL = "duvida"
SOURCES = ("persona", "company")

_HEADING = re.compile(r"^\s{0,3}(#{1,6}\s+\S.*|[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9][A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9 ,/()&-]{3,60}:?)\s*$")
UNITS_MAX = 400


@dataclass(frozen=True)
class Unit:
    id: str
    source: str
    text: str
    heading: str | None = None


def split_units(source: str, text: str) -> list[Unit]:
    """Uma unidade por linha não vazia. Título de seção não é unidade: fica
    como `heading` das linhas seguintes, até o próximo título."""
    prefix = "p" if source == "persona" else "e"
    units: list[Unit] = []
    heading: str | None = None
    for line in (text or "").replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if _HEADING.match(line) and len(stripped) <= 80:
            heading = stripped
            continue
        units.append(Unit(id=f"{prefix}{len(units) + 1}", source=source, text=stripped, heading=heading))
    return units


def all_units(persona: str, company: str) -> list[Unit]:
    return (split_units("persona", persona) + split_units("company", company))[:UNITS_MAX]


_LIST_ITEM = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)])\s+")
MERGE_MAX_CHARS = 700


def _continues(prev: dict[str, Any], cur: dict[str, Any]) -> bool:
    """A unidade é continuação da anterior (mesmo exemplo ou mesmo parágrafo)?

    Mesma classificação, mesma seção, e nenhuma das duas é item de lista (ou a
    anterior termina em dois-pontos, anunciando o que vem). Sem isso, a busca
    por semelhança poderia levar só metade de um exemplo "Cliente: … / Sim: …".
    """
    same = all(prev[k] == cur[k] for k in ("source", "kind", "when", "heading"))
    if not same or len(prev["text"]) + len(cur["text"]) > MERGE_MAX_CHARS:
        return False
    if prev["text"].rstrip().endswith(":"):
        return True
    return not _LIST_ITEM.match(prev["text"].split("\n")[-1]) and not _LIST_ITEM.match(cur["text"])


def normalize(labels: list[dict[str, Any]] | None, units: list[Unit]) -> list[dict[str, Any]]:
    """Junta a classificação do modelo às unidades. O que vier fora do
    catálogo, ou não vier, vira `regra` (vai sempre): errar para o lado de
    mandar, nunca de esconder uma instrução do cliente."""
    by_id = {str(item.get("id")): item for item in labels or [] if isinstance(item, dict)}
    out: list[dict[str, Any]] = []
    for u in units:
        item = by_id.get(u.id) or {}
        kind = item.get("kind") if item.get("kind") in KINDS else "regra"
        when = [m for m in MOMENTS if m in (item.get("when") or [])]
        if kind == "orientacao" and not when:
            kind = "regra"
        if kind != "orientacao":
            when = []
        block = {
            "id": u.id,
            "source": u.source,
            "kind": kind,
            "when": when,
            "text": u.text,
            "heading": u.heading,
        }
        if out and _continues(out[-1], block):
            out[-1] = {**out[-1], "text": out[-1]["text"] + "\n" + u.text}
        else:
            out.append(block)
    return out


def moments(
    *,
    plan_kind: str | None,
    first_reply: bool,
    scheduling: bool,
    answering: bool,
    collecting: bool,
) -> list[str]:
    """Momentos ativos do turno, decididos pelo plano e pelo estado (código)."""
    out: list[str] = []
    # Abertura só quando o plano é abrir a conversa. Primeira resposta a um
    # pedido específico (marcar, uma pergunta) segue o pedido, não o roteiro
    # de abertura; a instrução do plano já manda se apresentar.
    if plan_kind == "greet" or (first_reply and plan_kind == "converse" and not answering):
        out.append("abertura")
    if plan_kind in ("handoff",):
        out.append("transferencia")
        return out
    if plan_kind in ("farewell", "confirm_completion"):
        out.append("encerramento")
    if scheduling:
        out.append("agendamento")
    if answering:
        out.append(TOPICAL)
    if (collecting and not scheduling) or plan_kind in ("greet", "converse"):
        out.append("conducao")
    return out


def always(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [b for b in blocks if b.get("kind") in ALWAYS_KINDS]


def situational(blocks: list[dict[str, Any]], active: list[str]) -> list[dict[str, Any]]:
    """Orientações dos momentos ativos, fora as de `duvida` (essas entram por semelhança)."""
    wanted = set(active) - {TOPICAL}
    return [b for b in blocks if b.get("kind") == "orientacao" and wanted & set(b.get("when") or [])]


def topical(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [b for b in blocks if b.get("kind") == "orientacao" and TOPICAL in (b.get("when") or [])]


def render(blocks: list[dict[str, Any]]) -> str:
    """Unidades na ordem do texto original, com o título da seção uma vez."""
    lines: list[str] = []
    last: tuple[str, str | None] | None = None
    for b in blocks:
        key = (str(b.get("source")), b.get("heading"))
        if b.get("heading") and key != last:
            lines.append(str(b["heading"]))
        last = key
        lines.append(str(b.get("text") or ""))
    return "\n".join(lines)


def order(blocks: list[dict[str, Any]], reference: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Devolve `blocks` sem repetição, na ordem em que aparecem em `reference`."""
    ids = {b["id"] for b in blocks}
    return [b for b in reference if b["id"] in ids]
