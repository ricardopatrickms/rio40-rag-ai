"""Estado da thread (contrato 6, seção 8). Código puro sobre dicts simples.

O estado é um dict de tipos JSON (o serializador do checkpointer só aceita os
tipos seguros). Campos de cada intenção:

    {"status": pending|valid|invalid|declined|skipped, "value", "attempts",
     "asks", "explained", "last_error"}

`attempts` conta respostas inválidas, não perguntas enviadas (seção 8.3):
falha de entrega nunca consome tentativa.
"""

import copy
from typing import Any

from kontaty_ai.engine.config import AgentConfig, Intent
from kontaty_ai.engine.text import normalize_key, reply_hash

PENDING = "pending"
VALID = "valid"
INVALID = "invalid"
DECLINED = "declined"
SKIPPED = "skipped"

# Resolvidos: não impedem a conclusão (o `skip` da recusa segue sem o dado).
RESOLVED = {VALID, SKIPPED}

# Quantas respostas enviadas guardamos para não repetir.
SENT_HASHES_MAX = 60


def new_field() -> dict[str, Any]:
    return {
        "status": PENDING,
        "value": None,
        "attempts": 0,
        "asks": 0,
        "explained": False,
        "last_error": None,
    }


def empty_state(cfg: AgentConfig) -> dict[str, Any]:
    default = cfg.default_key
    return {
        "config_version": cfg.version,
        "intent_stack": [default] if default else [],
        "fields": {},
        "completed": [],
        "ended": [],
        "intent_turns": {},
        "offered_slots": [],
        "sent_reply_hashes": [],
        "qualification": "indefinido",
        "qualification_reason": None,
        "replies": 0,
        "rehydrated": False,
        "booked_at": None,
        "last_asked": None,
        "turn_count": 0,
        "config_changes": [],
    }


def clone(state: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(state)


# Chaves do estado que são objetos (as demais são listas ou valores simples).
DICT_KEYS = ("fields", "intent_turns")


def ensure_fields(cfg: AgentConfig, state: dict[str, Any]) -> dict[str, Any]:
    """Alinha o estado à versão da config (caso F da seção 9.6).

    Campos removidos saem; campos novos entram pendentes; intenções que sumiram
    saem da pilha. A mudança fica registrada em `config_changes`.
    """
    out = clone(state)
    # Estado que passou por PHP (simulador) volta com objeto vazio como lista vazia.
    for key in DICT_KEYS:
        if not isinstance(out.get(key), dict):
            out[key] = {}
    fields: dict[str, dict[str, Any]] = out["fields"]
    for k in list(fields):
        if not isinstance(fields[k], dict):
            fields[k] = {}
    keys = {i.key for i in cfg.intents}
    changed = False
    for intent in cfg.intents:
        current = fields.setdefault(intent.key, {})
        wanted = {f.key for f in intent.fields}
        for f in intent.fields:
            if f.key not in current:
                current[f.key] = new_field()
                changed = changed or out.get("config_version") not in (None, cfg.version)
        for k in list(current):
            if k not in wanted:
                del current[k]
                changed = True
    for k in list(fields):
        if k not in keys:
            del fields[k]
            changed = True
    stack = [k for k in out.get("intent_stack", []) if k in keys]
    if not stack and cfg.default_key:
        stack = [cfg.default_key]
    out["intent_stack"] = stack
    out["completed"] = [k for k in out.get("completed", []) if k in keys]
    out["ended"] = [k for k in out.get("ended", []) if k in keys]
    # Quais valores não saem em texto aberto (GET /v1/threads, logs).
    out["sensitive"] = sorted([i.key, f.key] for i in cfg.intents for f in i.fields if f.sensitive)
    if out.get("config_version") != cfg.version:
        if out.get("config_version") is not None and changed:
            out.setdefault("config_changes", []).append(
                {"from": out.get("config_version"), "to": cfg.version}
            )
            out["config_changes"] = out["config_changes"][-10:]
        out["config_version"] = cfg.version
    return out


def active_key(state: dict[str, Any]) -> str | None:
    stack = state.get("intent_stack") or []
    return stack[-1] if stack else None


def field_state(state: dict[str, Any], intent_key: str, field_key: str) -> dict[str, Any]:
    return state.setdefault("fields", {}).setdefault(intent_key, {}).setdefault(field_key, new_field())


def pending_fields(state: dict[str, Any], intent: Intent) -> list[str]:
    fs = state.get("fields", {}).get(intent.key, {})
    return [f.key for f in intent.fields if fs.get(f.key, {}).get("status", PENDING) in (PENDING, INVALID)]


def invalid_fields(state: dict[str, Any], intent: Intent) -> list[str]:
    fs = state.get("fields", {}).get(intent.key, {})
    return [f.key for f in intent.fields if fs.get(f.key, {}).get("status") == INVALID]


def remember_reply(state: dict[str, Any], text: str) -> None:
    hashes = state.setdefault("sent_reply_hashes", [])
    h = reply_hash(text)
    if h not in hashes:
        hashes.append(h)
    del hashes[:-SENT_HASHES_MAX]


def rehydrate(cfg: AgentConfig, context: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    """Estado novo a partir dos fatos do turno (seção 8 do contrato, caso D da 9.6).

    Campos já coletados em `leads.fields` (e o e-mail do contato) viram `valid`;
    `booked_at` conclui a intenção de agenda; o histórico dá a contagem de
    respostas e os hashes do que já foi enviado. Tentativas recomeçam do zero.
    """
    state = ensure_fields(cfg, empty_state(cfg))
    state["rehydrated"] = True
    known: dict[str, str] = {}
    lead = context.get("lead") or {}
    for item in lead.get("fields") or []:
        label = str(item.get("label") or "")
        value = item.get("value")
        if label and value not in (None, ""):
            known[normalize_key(label)] = str(value)
    contact = context.get("contact") or {}
    contact_email = contact.get("email")

    for intent in cfg.intents:
        for f in intent.fields:
            value = known.get(f.key)
            if value is None and f.type == "email" and contact_email:
                value = str(contact_email)
            if value is None or f.type == "slot":
                continue
            fs = field_state(state, intent.key, f.key)
            fs.update({"status": VALID, "value": value})

    booked_at = context.get("booked_at")
    if booked_at:
        state["booked_at"] = booked_at
        for intent in cfg.intents:
            if intent.is_scheduling:
                for f in intent.fields:
                    if f.type == "slot":
                        field_state(state, intent.key, f.key).update({"status": VALID, "value": booked_at})
                if intent.key not in state["completed"]:
                    state["completed"].append(intent.key)

    for msg in history:
        if msg.get("role") == "assistant" and msg.get("text"):
            state["replies"] += 1
            remember_reply(state, str(msg["text"]))
    return state


def summary(cfg: AgentConfig, state: dict[str, Any], step: str) -> dict[str, Any]:
    """O `state` da resposta (contrato 6, seção 2.2): sem valores, só status."""
    key = active_key(state)
    intent = cfg.intent(key)
    fs = state.get("fields", {}).get(key or "", {})
    return {
        "intent": key,
        "step": step,
        "pending": pending_fields(state, intent) if intent else [],
        "invalid": invalid_fields(state, intent) if intent else [],
        "attempts": {k: v.get("attempts", 0) for k, v in fs.items() if v.get("attempts")},
        "completed": list(state.get("completed", [])),
    }


def public_view(state: dict[str, Any]) -> dict[str, Any]:
    """Estado para a tela do contato e o suporte: valor sensível nunca sai."""
    out = clone(state)
    sensitive = {tuple(x) for x in out.get("sensitive") or []}
    for ikey, fields in out.get("fields", {}).items():
        for fkey, fs in fields.items():
            if ((ikey, fkey) in sensitive or fkey in ("cpf", "cnpj")) and fs.get("value") is not None:
                fs["value"] = "***"
    out.pop("sent_reply_hashes", None)
    return out
