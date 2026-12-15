"""Resposta por modelo, sem IA (`render_template`, seção 11.2 do planejamento).

Responde sem chamar o Gemini só quando todas valem:
- o plano é parametrizável (pedir campo, pedir de novo, confirmar, transferir);
- a intenção está em `template_when_possible`;
- não é a primeira resposta da conversa (a abertura sempre é gerada);
- o lead não fez pergunta nem trouxe assunto novo;
- há um modelo que ainda não foi enviado nesta conversa (2 a 3 variações).
"""

from typing import Any

from kontaty_ai.engine.config import AgentConfig, Intent
from kontaty_ai.engine.decide import TEMPLATE_PLANS
from kontaty_ai.engine.text import join_options, reply_hash

ACKS = ["Anotado!", "Perfeito!", "Obrigado!"]

CONFIRM_BOOKED = [
    "Pronto! Ficou marcado para {horario}. Até lá!",
    "Combinado: {horario} está reservado pra você.",
]
CONFIRM_GENERIC = [
    "Perfeito, anotei tudo! Obrigado.",
    "Tudo certo, já registrei suas informações.",
]
HANDOFF = [
    "Vou chamar alguém da equipe pra continuar com você, só um instante.",
    "Já passei sua conversa para a equipe; em breve alguém te responde por aqui.",
]


def _intent_for(cfg: AgentConfig, plan: dict[str, Any]) -> Intent | None:
    return cfg.intent(plan.get("intent")) or cfg.default_intent


def options_text(field_type: str, options: list[str], slots: list[dict[str, str]]) -> str:
    if field_type == "slot":
        return join_options([s.get("label") or s.get("start", "") for s in slots[:3]])
    return join_options(options)


def slot_label(start: str | None, slots: list[dict[str, str]]) -> str:
    for s in slots:
        if s.get("start") == start and s.get("label"):
            return s["label"]
    return start or ""


def fill(template: str, *, label: str = "", opcoes: str = "", erro: str = "", horario: str = "") -> str:
    out = template
    for key, value in (("{label}", label), ("{opcoes}", opcoes), ("{erro}", erro), ("{horario}", horario)):
        out = out.replace(key, value)
    return " ".join(out.split())


def can_use(
    cfg: AgentConfig, state: dict[str, Any], plan: dict[str, Any], *, asked_question: bool, first_reply: bool
) -> bool:
    if plan.get("kind") not in TEMPLATE_PLANS or first_reply or asked_question:
        return False
    if plan.get("explain") or plan.get("answer"):
        return False
    if any(n == "greeting" or n.startswith("intent_ended") for n in plan.get("notes", [])):
        return False
    intent = _intent_for(cfg, plan)
    return intent is not None and intent.reply_mode == "template_when_possible"


def render_template(
    cfg: AgentConfig,
    state: dict[str, Any],
    plan: dict[str, Any],
    *,
    slots: list[dict[str, str]],
    acknowledged: bool,
    asked_question: bool,
    first_reply: bool,
) -> dict[str, Any] | None:
    """{text, template_key} com o primeiro modelo ainda não enviado, ou None (gera)."""
    if not can_use(cfg, state, plan, asked_question=asked_question, first_reply=first_reply):
        return None
    intent = _intent_for(cfg, plan)
    assert intent is not None
    kind = plan["kind"]
    sent = set(state.get("sent_reply_hashes") or [])
    candidates: list[tuple[str, str]] = []

    if kind in ("ask_field", "reask_invalid"):
        f = intent.field(plan.get("field") or "")
        if f is None:
            return None
        if f.type == "slot" and not slots:
            return None
        templates = f.ask_templates if kind == "ask_field" else f.invalid_templates
        opcoes = options_text(f.type, f.options, slots)
        prefix = ""
        if acknowledged and kind == "ask_field":
            prefix = ACKS[int(state.get("turn_count", 0)) % len(ACKS)] + " "
        for i, t in enumerate(templates):
            text = fill(t, label=f.label, opcoes=opcoes, erro=plan.get("error") or "")
            candidates.append(
                (f"{intent.key}.{f.key}.{'ask' if kind == 'ask_field' else 'invalid'}.{i}", prefix + text)
            )
    elif kind == "confirm_completion":
        booked = state.get("booked_at") if "booked" in plan.get("notes", []) else None
        pool = CONFIRM_BOOKED if booked else CONFIRM_GENERIC
        for i, t in enumerate(pool):
            text = fill(t, horario=slot_label(booked, slots))
            candidates.append((f"confirm.{'booked' if booked else 'generic'}.{i}", text))
    elif kind == "handoff":
        if plan.get("reason", "").startswith("limit:"):
            return None
        for i, t in enumerate(HANDOFF):
            candidates.append((f"handoff.{i}", t))

    for key, text in candidates:
        if text and reply_hash(text) not in sent:
            return {"text": text, "template_key": key}
    return None
