"""Permissões do agente (capacidades), conferidas pelo código. Código puro.

O plano e o modelo propõem; aqui se decide o que sai para o Laravel. Ação
fora das permissões, ou com argumento fora do permitido (etapa, etiqueta),
não sai: vai para `blocked`, com o motivo, no `debug` do turno.

Sem `permissions` na config (snapshot de antes das capacidades), vale o que
as intenções pedem, como sempre foi. Transferir para humano é sempre
permitido: é garantia do cliente.
"""

from typing import Any

from kontaty_ai.engine.config import AgentConfig

ALWAYS_ALLOWED = {"handoff"}


def _ids(values: Any) -> set[int]:
    out: set[int] = set()
    for v in values if isinstance(values, list) else []:
        try:
            out.add(int(v))
        except (TypeError, ValueError):
            continue
    return out


def check_action(cfg: AgentConfig, action: dict[str, Any]) -> str | None:
    """Motivo da recusa, ou None quando a ação é permitida."""
    perms = cfg.permissions
    name = str(action.get("name") or "")
    if perms is None or name in ALWAYS_ALLOWED:
        return None
    if name not in perms.actions:
        return "capacidade desligada"
    allowed = perms.actions[name]
    args = action.get("args") or {}
    if name == "place_in_pipeline":
        try:
            stage = int(args.get("stage_id"))
        except (TypeError, ValueError):
            return "etapa não informada"
        if stage not in _ids(allowed.get("stage_ids")):
            return "etapa fora das permitidas"
    elif name in ("update_contact", "update_lead"):
        key = str(args.get("field" if name == "update_contact" else "label") or "")
        if key not in [str(f) for f in allowed.get("fields") or []]:
            return "dado fora dos permitidos"
    elif name == "add_tag":
        tags = allowed.get("tags")
        if isinstance(tags, list) and str(args.get("tag") or "") not in [str(t) for t in tags]:
            return "etiqueta fora das permitidas"
    return None


def filter_actions(
    cfg: AgentConfig, actions: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(permitidas, recusadas com motivo)."""
    kept: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for a in actions:
        reason = check_action(cfg, a)
        if reason is None:
            kept.append(a)
        else:
            blocked.append({"name": a.get("name"), "reason": reason})
    return kept, blocked


def tool_allowed(cfg: AgentConfig, tool: str) -> bool:
    return cfg.permissions is None or tool in cfg.permissions.tools


def attachments_allowed(cfg: AgentConfig) -> bool:
    return cfg.permissions is None or "send_attachment" in cfg.permissions.actions
