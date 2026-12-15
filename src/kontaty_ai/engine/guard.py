"""Checagem da saída (`guard_output`, contrato 6 seção 7 e planejamento 14.4). Código puro.

Reprova (e devolve o motivo, que vai para a nova geração):
- resposta vazia ou fora do esquema;
- `attachment_id` fora dos anexos permitidos;
- horário ou data fora dos horários livres (do turno e já oferecidos) num
  agente que agenda, em qualquer plano; horário ou data que aparece nos
  textos da empresa (funcionamento, materiais) vale;
- e-mail, telefone ou CPF que não seja do próprio lead (nem da própria
  empresa, configurado na persona, no perfil ou nos materiais);
- resposta repetida (já enviada nesta conversa);
- mais de 1.000 caracteres.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from kontaty_ai.engine.text import reply_hash

MAX_CHARS = 1000

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CPF = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_PHONE = re.compile(r"(?<![\w])(?:\+?55[\s.-]?)?\(?\d{2}\)?[\s.-]?9?\d{4}[\s.-]?\d{4}(?![\w])|\+\d{10,15}\b")
_TIME = re.compile(r"\b([01]?\d|2[0-3])\s*(?:h(?![a-zà-ú])|:(?=[0-5]\d))\s*([0-5]\d)?(?!\d)", re.IGNORECASE)
# "1h com um professor", "aula de 2h", "1h30 por semana": duração, não horário.
_DURATION_BEFORE = re.compile(
    r"(?:\b(?:de|por|dura|duram|durar|duração|cerca de|uns|umas|só|apenas|mais|menos|em|tem|têm|são|é)\s+)$",
    re.IGNORECASE,
)
_DURATION_AFTER = re.compile(
    r"^\s*(?:com\b|de\s+(?:aula|duração|conversa|bate-papo|treino|sessão)|por\s+(?:semana|dia|mês|aula)|"
    r"semanais|diárias|seguidas|cada|/\s*(?:semana|dia))",
    re.IGNORECASE,
)
_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/\d{2,4})?\b")


@dataclass
class GuardContext:
    allowed_attachments: set[int] = field(default_factory=set)
    slots: list[dict[str, str]] = field(default_factory=list)
    booked_at: str | None = None
    about_schedule: bool = False
    # Textos do próprio lead (mensagens, campos, cadastro) e da empresa.
    lead_texts: list[str] = field(default_factory=list)
    company_texts: list[str] = field(default_factory=list)
    sent_hashes: set[str] = field(default_factory=set)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _instants(ctx: GuardContext) -> list[datetime]:
    out = []
    for value in [*(s.get("start", "") for s in ctx.slots), ctx.booked_at or ""]:
        try:
            out.append(datetime.fromisoformat(value))
        except ValueError:
            continue
    return out


def _is_duration(text: str, m: re.Match[str]) -> bool:
    """ "aula de 1h", "1h30 por semana", "1h com um professor". Depois de "com",
    só números pequenos: "15h com o professor" é horário; "1h com", duração."""
    if _DURATION_BEFORE.search(text[max(0, m.start() - 20) : m.start()]):
        return True
    after = _DURATION_AFTER.match(text[m.end() :])
    if not after:
        return False
    return not after.group(0).strip().lower().startswith("com") or int(m.group(1)) <= 4


def _company_times(ctx: GuardContext) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Horários e datas que a própria empresa escreveu (funcionamento, turmas)."""
    times: set[tuple[int, int]] = set()
    dates: set[tuple[int, int]] = set()
    for t in ctx.company_texts:
        for m in _TIME.finditer(t or ""):
            times.add((int(m.group(1)), int(m.group(2) or 0)))
        for m in _DATE.finditer(t or ""):
            dates.add((int(m.group(1)), int(m.group(2))))
    return times, dates


def _schedule_problem(text: str, ctx: GuardContext) -> str | None:
    instants = _instants(ctx)
    own_times, own_dates = _company_times(ctx)
    times = {(d.hour, d.minute) for d in instants} | own_times
    dates = {(d.day, d.month) for d in instants} | own_dates
    for m in _TIME.finditer(text):
        if _is_duration(text, m):
            continue
        hm = (int(m.group(1)), int(m.group(2) or 0))
        if hm not in times:
            return "citou um horário que não está na lista de horários livres"
    for m in _DATE.finditer(text):
        dm = (int(m.group(1)), int(m.group(2)))
        if dm not in dates:
            return "citou uma data que não está na lista de horários livres"
    return None


def _pii_problem(text: str, ctx: GuardContext) -> str | None:
    own = " ".join(ctx.lead_texts + ctx.company_texts)
    own_lower = own.lower()
    own_digits = {_digits(m.group(0)) for m in re.finditer(r"[\d().\s+-]{8,}", own)}
    own_digits = {d for d in own_digits if len(d) >= 8}
    for m in _EMAIL.finditer(text):
        if m.group(0).lower().rstrip(".") not in own_lower:
            return "citou um e-mail que não é do lead nem da empresa"
    for m in _CPF.finditer(text):
        d = _digits(m.group(0))
        if not any(d in o for o in own_digits):
            return "citou um CPF que não é do lead"
    for m in _PHONE.finditer(text):
        d = _digits(m.group(0))
        tail = d[-8:]
        if not any(tail in o for o in own_digits):
            return "citou um telefone que não é do lead nem da empresa"
    return None


def guard_output(reply: Any, attachment_id: Any, ctx: GuardContext) -> list[str]:
    """Motivos de reprovação (lista vazia = aprovada)."""
    if not isinstance(reply, str) or not reply.strip():
        return ["resposta vazia ou fora do esquema"]
    text = reply.strip()
    problems: list[str] = []
    if attachment_id not in (None, 0, "0", ""):
        try:
            att = int(attachment_id)
        except (TypeError, ValueError):
            att = -1
        if att not in ctx.allowed_attachments:
            problems.append("attachment_id fora dos anexos permitidos")
    if len(text) > MAX_CHARS:
        problems.append(f"passou de {MAX_CHARS} caracteres")
    if ctx.about_schedule:
        problem = _schedule_problem(text, ctx)
        if problem:
            problems.append(problem)
    problem = _pii_problem(text, ctx)
    if problem:
        problems.append(problem)
    if reply_hash(text) in ctx.sent_hashes:
        problems.append("repetiu uma resposta já enviada nesta conversa")
    return problems


def cited_slots(text: str, slots: list[dict[str, str]]) -> list[str]:
    """Horários da lista que a resposta citou (pelo rótulo ou pela hora e data).

    Vai para o estado (`slots_mentioned`): na próxima oferta, os já citados
    ficam por último, para não repetir os mesmos horários.
    """
    low = text.lower()
    times = {
        (int(m.group(1)), int(m.group(2) or 0)) for m in _TIME.finditer(text) if not _is_duration(text, m)
    }
    dates = {(int(m.group(1)), int(m.group(2))) for m in _DATE.finditer(text)}
    out: list[str] = []
    for s in slots:
        start = s.get("start") or ""
        label = (s.get("label") or "").strip().lower()
        if label and label in low:
            out.append(start)
            continue
        try:
            d = datetime.fromisoformat(start)
        except ValueError:
            continue
        if (d.hour, d.minute) in times and (not dates or (d.day, d.month) in dates):
            out.append(start)
    return out
