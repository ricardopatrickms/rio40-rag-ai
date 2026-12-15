"""`apply_turn` e `decide`: o coração do motor, em código puro (seção 11.4).

`apply_turn` roda uma vez por turno: escolhe a intenção (pilha), conta o turno
na intenção e passa os valores sugeridos pelo `understand` (ou pelo atalho)
pelos validadores. Só o validador põe um campo em `valid`.

`decide` não chama nada de fora e pode rodar de novo no mesmo turno (depois
de uma leitura de ferramenta) a partir do mesmo estado validado. A ordem:

0. sem mensagem nova → `silent`; limite estourado → `handoff`; spam antes da
   primeira resposta → `ignore`; conversa livre desligada e mensagem fora das
   intenções → `handoff` sem resposta (saudação sozinha → `silent`);
   despedida → `farewell`;
1. pedido de humano, urgência ou palavra-chave da regra → `handoff`;
2. recusa de campo obrigatório → `on_decline`;
3. tentativas esgotadas → `on_max_attempts`;
4. falta campo (na ordem, um por vez) → `ask_field` / `reask_invalid`; se o
   lead perguntou algo no meio da coleta, `converse` com o campo como
   próximo passo sugerido (`hold` quando ele pediu para esclarecer antes de
   seguir: aí o campo não é pedido nesta resposta);
5. conclusão cumprida → `confirm_completion` (ou `propose_actions` quando há
   ação que muda a resposta, hoje só `book_slot`);
6. sem intenção ativa → `converse` (ou `greet` numa saudação).

Autonomia controlada: conversa longa não expulsa ninguém para um humano
(`max_turns` não transfere mais); no `converse` o modelo decide se pede o
dado agora e declara o que pediu (`asked_field`), e o código confere.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from kontaty_ai.engine import capabilities, permissions, validators
from kontaty_ai.engine.config import AgentConfig, HandoffRules, Intent, IntentField
from kontaty_ai.engine.smalltalk import FAREWELL, GREETING
from kontaty_ai.engine.state import (
    DECLINED,
    INVALID,
    PENDING,
    SKIPPED,
    VALID,
    active_key,
    clone,
    field_state,
)
from kontaty_ai.engine.text import norm

# Planos que pedem um campo (o bloco "campos da intenção" entra no compose).
COLLECT_PLANS = {"ask_field", "reask_invalid"}
# Planos que o atalho por modelo pode responder sem IA (seção 11.2).
TEMPLATE_PLANS = {"ask_field", "reask_invalid", "confirm_completion", "handoff"}

SLOT_TOOL = "consultar_horarios"
MAX_POPS = 5


@dataclass
class Signals:
    """O que o turno sabe antes de decidir (vem do load, do atalho e do `understand`)."""

    has_messages: bool = True
    text: str = ""
    smalltalk: str | None = None
    intent_key: str | None = None
    values: dict[str, str] = field(default_factory=dict)
    shortcut: bool = False
    declined: list[str] = field(default_factory=list)
    asked_question: bool = False
    # O lead pediu para esclarecer algo antes de seguir com o passo pendente.
    defer_step: bool = False
    needs_material: bool = False
    wants_human: bool = False
    urgency: bool = False
    scheduling_interest: bool = False
    # Pergunta sobre pedido ou compra já feita (capacidade Consultar pedidos).
    about_order: bool = False
    suspicious: bool = False
    spam: bool = False
    qualification: str | None = None
    qualification_reason: str | None = None
    first_contact: bool = False
    engaged: bool = False
    now: str | None = None
    # Horários livres neste turno (context.slots ou consultar_horarios).
    slots: list[dict[str, str]] = field(default_factory=list)
    limit: str | None = None
    # Ferramentas que este turno pode chamar (intersecção token x modo).
    tools_allowed: set[str] = field(default_factory=set)
    reads_left: int = 2
    tried_tools: list[str] = field(default_factory=list)
    tool_ok: dict[str, bool] = field(default_factory=dict)


def collecting(plan: dict[str, Any]) -> bool:
    """O plano tem um dado da intenção em jogo: pedir agora (`ask_field`,
    `reask_invalid`) ou como próximo passo sugerido de um `converse`."""
    kind = plan.get("kind")
    return kind in COLLECT_PLANS or (kind == "converse" and bool(plan.get("field")))


@dataclass
class Decision:
    state: dict[str, Any]
    plan: dict[str, Any]


def _now(sig: Signals) -> datetime | None:
    if not sig.now:
        return None
    try:
        return datetime.fromisoformat(sig.now)
    except ValueError:
        return None


def valid_slots(state: dict[str, Any], sig: Signals) -> list[dict[str, str]]:
    """Horários do turno mais os oferecidos no anterior (contrato 5, tipo `slot`)."""
    slots = [dict(s) for s in sig.slots if s.get("start")]
    seen = {s["start"] for s in slots}
    for start in state.get("offered_slots") or []:
        if start not in seen:
            slots.append({"start": start, "label": ""})
            seen.add(start)
    return slots


def validation_context(f: IntentField, state: dict[str, Any], sig: Signals) -> validators.ValidationContext:
    v = f.validation
    return validators.ValidationContext(
        now=_now(sig),
        options=f.options,
        slots=valid_slots(state, sig),
        min=v.min if v else None,
        max=v.max if v else None,
        max_length=v.max_length if v else None,
    )


# apply_turn ----------------------------------------------------------------------


def _resolve_intent(cfg: AgentConfig, state: dict[str, Any], sig: Signals) -> str | None:
    """Empilha a intenção detectada (se não for a padrão nem já concluída)."""
    detected = cfg.intent(sig.intent_key)
    stack: list[str] = state["intent_stack"]
    if detected is None or (stack and stack[-1] == detected.key):
        return None
    if detected.is_default or detected.key in state.get("completed", []):
        return None
    if detected.key in state.get("ended", []):
        # O lead tinha desistido e voltou: recomeça os campos que travaram.
        state["ended"].remove(detected.key)
        for fs in state.get("fields", {}).get(detected.key, {}).values():
            if fs.get("status") in (DECLINED, INVALID):
                fs.update({"status": PENDING, "attempts": 0, "explained": False, "last_error": None})
    if detected.key in stack:
        stack.remove(detected.key)
    stack.append(detected.key)
    return detected.key


def _owner(cfg: AgentConfig, state: dict[str, Any], field_key: str) -> tuple[Intent, IntentField] | None:
    """Intenção dona do campo: a ativa primeiro, depois o resto da pilha, depois as outras."""
    keys = list(reversed(state.get("intent_stack", [])))
    done = set(state.get("completed", [])) | set(state.get("ended", []))
    keys += [i.key for i in cfg.intents if i.key not in keys and i.key not in done]
    for key in keys:
        intent = cfg.intent(key)
        if intent is None:
            continue
        f = intent.field(field_key)
        if f is not None:
            return intent, f
    return None


def apply_turn(
    cfg: AgentConfig, state: dict[str, Any], sig: Signals
) -> tuple[dict[str, Any], dict[str, Any]]:
    s = clone(state)
    applied: dict[str, Any] = {"valid": [], "invalid": {}, "pushed": None, "skipped": [], "declined": []}
    if not sig.has_messages:
        return s, applied
    s["turn_count"] = int(s.get("turn_count", 0)) + 1
    applied["pushed"] = _resolve_intent(cfg, s, sig)

    key = active_key(s)
    if key and not sig.smalltalk:
        turns = s.setdefault("intent_turns", {})
        turns[key] = int(turns.get(key, 0)) + 1

    for fkey, raw in sig.values.items():
        owner = _owner(cfg, s, fkey)
        if owner is None or raw in (None, ""):
            continue
        intent, f = owner
        fs = field_state(s, intent.key, f.key)
        is_active = intent.key == key
        if fs["status"] == VALID and not is_active:
            continue
        ok, value, error = validators.validate(f.type, raw, validation_context(f, s, sig))
        if ok:
            fs.update({"status": VALID, "value": value, "last_error": None})
            applied["valid"].append(
                {"intent": intent.key, "key": f.key, "label": f.label, "value": value, "maps_to": f.maps_to}
            )
        elif fs["status"] != VALID:
            fs.update({"status": INVALID, "attempts": int(fs.get("attempts", 0)) + 1, "last_error": error})
            applied["invalid"][f.key] = error

    intent = cfg.intent(key)
    if intent is not None:
        for fkey in sig.declined:
            f = intent.field(fkey)
            if f is None:
                continue
            fs = field_state(s, intent.key, f.key)
            if fs["status"] in (PENDING, INVALID) and f.key not in applied["invalid"]:
                fs["status"] = DECLINED
                applied["declined"].append(f.key)

        # Opcional perguntado no turno anterior e não respondido: segue sem ele
        # (hoje a IA não insiste em dado opcional).
        last = s.get("last_asked") or {}
        if last.get("intent") == intent.key and not sig.smalltalk and not sig.asked_question:
            f = intent.field(last.get("field") or "")
            if f is not None and not f.required:
                fs = field_state(s, intent.key, f.key)
                if fs["status"] == PENDING and f.key not in sig.values:
                    fs["status"] = SKIPPED
                    applied["skipped"].append(f.key)

    if sig.qualification == "desqualificado" and _has_qualify(cfg, s):
        s["qualification"] = "desqualificado"
        s["qualification_reason"] = sig.qualification_reason
    return s, applied


def _has_qualify(cfg: AgentConfig, state: dict[str, Any]) -> bool:
    return any(
        (i := cfg.intent(k)) is not None and i.action("qualify") is not None
        for k in state.get("intent_stack", [])
    )


# decide --------------------------------------------------------------------------


def _plan(kind: str, **extra: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "kind": kind,
        "intent": None,
        "field": None,
        "error": None,
        "reason": None,
        "actions": [],
        "answer": False,
        "explain": False,
        "hold": False,
        "notes": [],
    }
    base.update(extra)
    return base


def _rules(cfg: AgentConfig, intent: Intent | None) -> HandoffRules:
    if intent is not None:
        return intent.handoff_rules
    d = cfg.default_intent
    return d.handoff_rules if d else HandoffRules()


def keyword_hit(keywords: list[str], text: str) -> bool:
    n = f" {norm(text)} "
    return any(k and f" {norm(k)} " in n for k in keywords if norm(k))


def _handoff(cfg: AgentConfig, intent: Intent | None, reason: str, **extra: Any) -> dict[str, Any]:
    rules = _rules(cfg, intent)
    sector = rules.sector_id if rules.sector_id is not None else cfg.handoff.get("sector_id")
    return _plan(
        "handoff",
        intent=intent.key if intent else None,
        reason=reason,
        actions=[_action("handoff", {"sector_id": sector})],
        **extra,
    )


def _action(name: str, args: dict[str, Any]) -> dict[str, Any]:
    external = name == "book_slot"
    return {
        "name": name,
        "args": args,
        "kind": "external" if external else "local",
        "requires_result": external,
    }


def _end(state: dict[str, Any], key: str, default: str | None) -> None:
    """`end_intent`: a intenção sai da pilha sem concluir (e não volta sozinha)."""
    ended: list[str] = state.setdefault("ended", [])
    if key not in ended:
        ended.append(key)
    _pop(state, key, default)


def _pop(state: dict[str, Any], key: str, default: str | None) -> None:
    stack: list[str] = state["intent_stack"]
    if key in stack:
        stack.remove(key)
    if not stack and default:
        stack.append(default)


def completion_actions(cfg: AgentConfig, intent: Intent, state: dict[str, Any]) -> list[dict[str, Any]]:
    """Ações da conclusão (contrato 5, seção 7). O modelo nunca escolhe ids."""
    fs = state.get("fields", {}).get(intent.key, {})
    out: list[dict[str, Any]] = []
    for a in intent.on_complete_actions:
        args = a.args
        if a.action == "qualify":
            continue
        if a.action == "place_in_pipeline":
            if args.get("only_if") == "qualified" and state.get("qualification") != "qualificado":
                continue
            out.append(_action("place_in_pipeline", {"stage_id": args.get("stage_id")}))
        elif a.action == "book_slot":
            slot = next((f for f in intent.fields if f.type == "slot"), None)
            email = next((f for f in intent.fields if f.type == "email"), None)
            email_state = fs.get(email.key, {}) if email else {}
            out.append(
                _action(
                    "book_slot",
                    {
                        "slot_start": fs.get(slot.key, {}).get("value") if slot else None,
                        "email": email_state.get("value") if email_state.get("status") == VALID else None,
                        "invite_declined": bool(email and email_state.get("status") in (SKIPPED, DECLINED)),
                        "calendar": args.get("calendar") or cfg.capabilities.scheduling.calendar,
                    },
                )
            )
        elif a.action == "handoff":
            sector = args.get("sector_id", intent.handoff_rules.sector_id)
            out.append(_action("handoff", {"sector_id": sector}))
        elif a.action == "add_tag":
            out.append(_action("add_tag", {"tag": args.get("tag")}))
        elif a.action == "send_attachment":
            out.append(_action("send_attachment", {"material_id": args.get("material_id")}))
    return out


def _next_field(intent: Intent, state: dict[str, Any]) -> IntentField | None:
    fs = state.get("fields", {}).get(intent.key, {})
    for f in intent.fields:
        if fs.get(f.key, {}).get("status", PENDING) in (PENDING, INVALID):
            return f
    return None


def _can_read(cfg: AgentConfig, intent: Intent, tool: str, sig: Signals) -> bool:
    return (
        tool in intent.allowed_tools
        and permissions.tool_allowed(cfg, tool)
        and tool in sig.tools_allowed
        and not sig.suspicious
        and sig.reads_left > 0
        and tool not in sig.tried_tools
    )


def _can_read_orders(cfg: AgentConfig, sig: Signals) -> bool:
    tool = capabilities.ORDERS_TOOL
    return (
        capabilities.orders_enabled(cfg)
        and tool in sig.tools_allowed
        and not sig.suspicious
        and sig.reads_left > 0
        and tool not in sig.tried_tools
    )


OUT_OF_SCOPE = "out_of_scope"


def _out_of_scope(cfg: AgentConfig, s: dict[str, Any], intent: Intent | None) -> bool:
    """Com a conversa livre desligada, está fora do escopo o que cai na
    intenção padrão de conversa (sem dados a coletar) ou numa intenção já
    encerrada. Uma intenção padrão que coleta dados (qualificação) é um
    fluxo de verdade e segue normal."""
    if capabilities.open_conversation(cfg):
        return False
    if intent is None:
        return True
    if intent.key in s.get("completed", []) + s.get("ended", []):
        return True
    return intent.key == cfg.default_key and not intent.fields


def _converse(intent_key: str | None, sig: Signals, notes: list[str]) -> dict[str, Any]:
    return _plan("converse", intent=intent_key, answer=sig.asked_question, notes=notes)


def decide(cfg: AgentConfig, state: dict[str, Any], sig: Signals) -> Decision:
    s = clone(state)

    if not sig.has_messages:
        return Decision(s, _plan("silent"))
    if sig.limit:
        return Decision(s, _handoff(cfg, cfg.intent(active_key(s)), f"limit:{sig.limit}"))
    if sig.spam and not sig.engaged and int(s.get("replies", 0)) == 0:
        return Decision(s, _plan("ignore", reason="spam"))

    intent = cfg.intent(active_key(s))
    if _out_of_scope(cfg, s, intent):
        # Conversa livre desligada: a IA só entra nas intenções configuradas.
        # Saudação ou despedida sozinha: espera a próxima mensagem dizer o
        # assunto. O resto vai para a equipe, sem resposta da IA.
        if sig.smalltalk in (GREETING, FAREWELL):
            return Decision(s, _plan("silent", reason=OUT_OF_SCOPE))
        return Decision(s, _handoff(cfg, intent, OUT_OF_SCOPE))

    if sig.smalltalk == FAREWELL:
        return Decision(s, _plan("farewell", intent=intent.key if intent else None))

    # 1. Transferência pedida, urgência ou palavra-chave.
    rules = _rules(cfg, intent)
    if sig.wants_human and rules.on_request:
        return Decision(s, _handoff(cfg, intent, "requested"))
    if sig.urgency and rules.on_urgency:
        return Decision(s, _handoff(cfg, intent, "urgency"))
    if rules.keywords and keyword_hit(rules.keywords, sig.text):
        return Decision(s, _handoff(cfg, intent, "keyword"))

    # Pergunta sobre pedido: lê os pedidos do contato uma vez e segue o turno.
    if sig.about_order and _can_read_orders(cfg, sig):
        return Decision(
            s, _plan("read_tool", intent=intent.key if intent else None, tool=capabilities.ORDERS_TOOL)
        )

    if sig.smalltalk == GREETING:
        nxt = (
            _next_field(intent, s)
            if intent is not None
            and intent.key not in s.get("completed", []) + s.get("ended", [])
            and int(s.get("replies", 0)) > 0
            else None
        )
        if nxt is not None and not (nxt.type == "slot" and not valid_slots(s, sig)):
            s["last_asked"] = {"intent": intent.key, "field": nxt.key}  # type: ignore[union-attr]
            return Decision(s, _plan("ask_field", intent=intent.key, field=nxt.key, notes=["greeting"]))  # type: ignore[union-attr]
        return Decision(s, _plan("greet", intent=intent.key if intent else None))

    notes: list[str] = []
    for _ in range(MAX_POPS):
        key = active_key(s)
        intent = cfg.intent(key)
        if intent is None or key in s.get("completed", []) or key in s.get("ended", []):
            return Decision(s, _converse(key, sig, notes))
        if intent.completion_criteria.type == "never" and not intent.fields:
            return Decision(s, _converse(key, sig, notes))
        fs = s["fields"].setdefault(intent.key, {})
        popped = False

        # 2. Recusa.
        for f in intent.fields:
            st = field_state(s, intent.key, f.key)
            if st["status"] != DECLINED:
                continue
            if not f.required or f.on_decline == "skip":
                st["status"] = SKIPPED
                continue
            if f.on_decline == "handoff":
                return Decision(s, _handoff(cfg, intent, f"declined:{f.key}", field=f.key))
            if f.on_decline == "end_intent":
                _end(s, intent.key, cfg.default_key)
                notes.append(f"intent_ended:{intent.key}")
                popped = True
                break
            # explain_once: explica uma vez e pergunta de novo; recusou de novo, humano.
            if st.get("explained"):
                return Decision(s, _handoff(cfg, intent, f"declined_twice:{f.key}", field=f.key))
            st["explained"] = True
            st["status"] = PENDING
            s["last_asked"] = {"intent": intent.key, "field": f.key}
            kind = "converse" if sig.asked_question else "ask_field"
            return Decision(
                s,
                _plan(
                    kind, intent=intent.key, field=f.key, explain=True, answer=sig.asked_question, notes=notes
                ),
            )
        if popped:
            continue

        # 3. Tentativas esgotadas.
        for f in intent.fields:
            st = fs.get(f.key) or {}
            if st.get("status") != INVALID or int(st.get("attempts", 0)) < f.max_attempts:
                continue
            action = f.on_max_attempts
            if action == "skip" and not f.required:
                st["status"] = SKIPPED
                continue
            if action == "end_intent":
                _end(s, intent.key, cfg.default_key)
                notes.append(f"intent_ended:{intent.key}")
                popped = True
                break
            # handoff, ou skip num obrigatório (a config não deveria permitir).
            return Decision(s, _handoff(cfg, intent, f"max_attempts:{f.key}", field=f.key))
        if popped:
            continue

        # 4. Falta campo: o próximo, na ordem, um por vez.
        nxt = _next_field(intent, s)
        if nxt is not None and sig.asked_question and sig.defer_step:
            # Primeiro a dúvida: nada de pedir o campo (nem ler a agenda) agora.
            return Decision(
                s,
                _plan("converse", intent=intent.key, field=nxt.key, answer=True, hold=True, notes=notes),
            )
        if nxt is not None:
            if nxt.type == "slot" and not valid_slots(s, sig):
                if _can_read(cfg, intent, SLOT_TOOL, sig):
                    return Decision(s, _plan("read_tool", intent=intent.key, field=nxt.key, tool=SLOT_TOOL))
                return Decision(s, _handoff(cfg, intent, "no_slots", field=nxt.key))
            st = field_state(s, intent.key, nxt.key)
            if sig.asked_question:
                # Responde primeiro; pedir o dado nesta resposta fica a critério
                # do modelo, que declara o que pediu.
                kind = "converse"
            elif st["status"] == INVALID:
                kind = "reask_invalid"
            else:
                kind = "ask_field"
            s["last_asked"] = {"intent": intent.key, "field": nxt.key}
            return Decision(
                s,
                _plan(
                    kind,
                    intent=intent.key,
                    field=nxt.key,
                    error=st.get("last_error") if st["status"] == INVALID else None,
                    answer=sig.asked_question,
                    notes=notes,
                ),
            )

        # 5. Conclusão.
        criteria = intent.completion_criteria
        if criteria.type == "never":
            return Decision(s, _converse(key, sig, notes))
        if criteria.type == "tool_success":
            tool = criteria.tool or ""
            if tool not in sig.tool_ok:
                if _can_read(cfg, intent, tool, sig):
                    return Decision(s, _plan("read_tool", intent=intent.key, tool=tool))
                return Decision(s, _handoff(cfg, intent, "tool_unavailable"))
            if not sig.tool_ok[tool]:
                return Decision(s, _handoff(cfg, intent, "tool_failed"))
        if sig.suspicious:
            # Turno com suspeita de injeção: sem ações, a conclusão fica para depois.
            return Decision(s, _converse(key, sig, [*notes, "suspicious"]))

        if intent.action("qualify") is not None and sig.qualification in ("qualificado", "desqualificado"):
            s["qualification"] = sig.qualification
            s["qualification_reason"] = sig.qualification_reason
        s.setdefault("completed", []).append(intent.key)
        actions = completion_actions(cfg, intent, s)
        _pop(s, intent.key, cfg.default_key)
        s["last_asked"] = None
        kind = "propose_actions" if any(a["requires_result"] for a in actions) else "confirm_completion"
        return Decision(
            s,
            _plan(
                kind,
                intent=intent.key,
                actions=actions,
                answer=sig.asked_question,
                handoff=any(a["name"] == "handoff" for a in actions),
                notes=notes,
            ),
        )

    return Decision(s, _handoff(cfg, cfg.intent(active_key(s)), "loop"))


# Resultado das ações que mudam a resposta (resume) -----------------------------------


def after_actions(
    cfg: AgentConfig,
    state: dict[str, Any],
    plan: dict[str, Any],
    results: list[dict[str, Any]],
    new_slots: list[dict[str, str]] | None,
) -> Decision:
    """Aplica o resultado do `book_slot` (seção 3 do contrato).

    Sucesso: confirma. `slot_taken`: volta à coleta do horário com as novas
    opções. Outra falha: `handoff` com aviso.
    """
    s = clone(state)
    intent = cfg.intent(plan.get("intent"))
    pending = [a for a in plan.get("actions", []) if a.get("requires_result")]
    by_key = {r.get("idempotency_key"): r for r in results}
    local = [a for a in plan.get("actions", []) if not a.get("requires_result")]

    for action in pending:
        result = by_key.get(action.get("idempotency_key")) or {}
        if result.get("status") == "succeeded":
            data = result.get("result") or {}
            s["booked_at"] = data.get("booked_at") or action["args"].get("slot_start")
            continue
        error = ((result.get("result") or {}).get("error_code")) if result else "missing_result"
        if error == "slot_taken" and intent is not None and new_slots:
            if intent.key in s.get("completed", []):
                s["completed"].remove(intent.key)
            stack = s["intent_stack"]
            if intent.key in stack:
                stack.remove(intent.key)
            stack.append(intent.key)
            slot = next((f for f in intent.fields if f.type == "slot"), None)
            if slot is not None:
                st = field_state(s, intent.key, slot.key)
                st.update(
                    {"status": INVALID, "value": None, "last_error": "esse horário acabou de ser ocupado"}
                )
                s["last_asked"] = {"intent": intent.key, "field": slot.key}
                s["offered_slots"] = [x["start"] for x in new_slots if x.get("start")]
                return Decision(
                    s,
                    _plan(
                        "reask_invalid",
                        intent=intent.key,
                        field=slot.key,
                        error="esse horário acabou de ser ocupado",
                        notes=["slot_taken"],
                    ),
                )
        return Decision(
            s, _handoff(cfg, intent, f"action_failed:{error or 'unknown'}", notes=["action_failed"])
        )

    out = dict(plan)
    out["kind"] = "confirm_completion"
    out["actions"] = local
    out["notes"] = [*plan.get("notes", []), "booked"]
    return Decision(s, out)
