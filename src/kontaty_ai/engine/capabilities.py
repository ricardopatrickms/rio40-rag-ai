"""Capacidades novas (fase 4): atualizar contato e lead, mover no funil,
consultar pedidos. Código puro.

O `understand` declara o que o cliente informou ou corrigiu (`updates`) e a
etapa a que a conversa chegou (`move_to_stage`); aqui o código confere tudo
(capacidade ligada, campo ou etapa permitidos, valor válido) e transforma em
ações locais, que o Laravel executa no aceite do turno (e confere de novo).

Só com `permissions` na config: snapshot antigo não tem as capacidades novas.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from kontaty_ai.engine import validators
from kontaty_ai.engine.config import AgentConfig
from kontaty_ai.engine.text import normalize_key

ORDERS_TOOL = "consultar_pedido"
LEAD_VALUE_MAX = 200

# Dados do contato que a IA pode gravar: código no prompt, tipo, rótulo.
CONTACT_TARGETS = {
    "name": ("contato_nome", "name", "Nome do contato"),
    "email": ("contato_email", "email", "E-mail do contato"),
}


@dataclass(frozen=True)
class Target:
    code: str
    kind: str  # "contact" ou "lead"
    key: str  # campo do contato (name, email) ou rótulo do lead
    label: str
    type: str


def _perm(cfg: AgentConfig, action: str) -> dict[str, Any] | None:
    if cfg.permissions is None:
        return None
    return cfg.permissions.actions.get(action)


def update_targets(cfg: AgentConfig) -> list[Target]:
    """Os dados que a IA pode atualizar neste agente."""
    out: list[Target] = []
    contact = _perm(cfg, "update_contact")
    if contact is not None and cfg.capabilities.contact_update.enabled:
        allowed = {str(f) for f in contact.get("fields") or []}
        for key in cfg.capabilities.contact_update.fields:
            if key in CONTACT_TARGETS and key in allowed:
                code, type_, label = CONTACT_TARGETS[key]
                out.append(Target(code, "contact", key, label, type_))
    lead = _perm(cfg, "update_lead")
    if lead is not None and cfg.capabilities.lead_update.enabled:
        allowed = {str(f) for f in lead.get("fields") or []}
        seen: set[str] = set()
        for label in cfg.capabilities.lead_update.fields:
            key = normalize_key(label)
            if label not in allowed or not key or key in seen:
                continue
            seen.add(key)
            type_ = "email" if key == "email" else "text"
            out.append(Target(f"lead_{key}", "lead", label, label, type_))
    return out


def stage_targets(cfg: AgentConfig) -> list[dict[str, Any]]:
    """Etapas para onde a IA pode mover: marcadas na capacidade e nas permissões."""
    perm = _perm(cfg, "place_in_pipeline")
    pipeline = cfg.capabilities.pipeline
    if perm is None or not pipeline.enabled:
        return []
    allowed = {int(x) for x in perm.get("stage_ids") or [] if str(x).lstrip("-").isdigit()}
    marked = set(pipeline.stage_ids)
    return [
        {"id": s.id, "name": s.name or f"Etapa {s.id}", "pipeline": s.pipeline}
        for s in pipeline.stages
        if s.id in allowed and s.id in marked
    ]


def orders_enabled(cfg: AgentConfig) -> bool:
    return (
        cfg.permissions is not None
        and cfg.capabilities.orders.enabled
        and ORDERS_TOOL in cfg.permissions.tools
    )


def open_conversation(cfg: AgentConfig) -> bool:
    return cfg.capabilities.conversation.enabled


def _now(now: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(now) if now else None
    except ValueError:
        return None


def declared_actions(
    cfg: AgentConfig, state: dict[str, Any], understanding: dict[str, Any], now: str | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(ações conferidas, recusadas com motivo). Atualiza `state["stage_moved"]`.

    Turno com suspeita de injeção não gera ação nenhuma.
    """
    if understanding.get("suspicious_injection"):
        return [], []
    actions: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    targets = {t.code: t for t in update_targets(cfg)}
    ctx = validators.ValidationContext(now=_now(now), max_length=LEAD_VALUE_MAX)
    for code, raw in (understanding.get("updates") or {}).items():
        target = targets.get(code)
        if target is None:
            refused.append({"name": "update", "reason": "dado fora dos permitidos"})
            continue
        ok, value, error = validators.validate(target.type, raw, ctx)
        if not ok:
            refused.append({"name": f"update_{target.kind}", "reason": f"valor inválido ({error})"})
            continue
        if target.kind == "contact":
            actions.append(_local("update_contact", {"field": target.key, "value": value}))
        else:
            actions.append(_local("update_lead", {"label": target.key, "value": value}))

    stage = understanding.get("move_to_stage")
    if stage is not None:
        ids = {s["id"] for s in stage_targets(cfg)}
        if stage not in ids:
            refused.append({"name": "place_in_pipeline", "reason": "etapa fora das permitidas"})
        elif state.get("stage_moved") != stage:
            state["stage_moved"] = stage
            actions.append(_local("place_in_pipeline", {"stage_id": stage, "source": "ai"}))
    return actions, refused


def _local(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "args": args, "kind": "local", "requires_result": False}
