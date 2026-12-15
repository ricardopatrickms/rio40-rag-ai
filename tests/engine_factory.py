"""Configs de agente para os testes do motor (formato do contrato da etapa 5)."""

from typing import Any

from kontaty_ai.engine.config import AgentConfig
from kontaty_ai.engine.decide import Decision, Signals, apply_turn, decide
from kontaty_ai.engine.state import empty_state, ensure_fields

NOW = "2026-12-06T10:00:00-03:00"
SLOTS = [
    {"start": "2026-12-08T18:00:00-03:00", "label": "terça-feira 08/12 às 18h00"},
    {"start": "2026-12-09T10:00:00-03:00", "label": "quarta-feira 09/12 às 10h00"},
]


def field(key: str, type_: str = "text", required: bool = True, **extra: Any) -> dict[str, Any]:
    base = {
        "key": key,
        "label": extra.pop("label", key.capitalize()),
        "type": type_,
        "required": required,
        "position": extra.pop("position", 0),
        "validation": extra.pop("validation", None),
        "max_attempts": extra.pop("max_attempts", 3),
        "on_max_attempts": extra.pop("on_max_attempts", "handoff" if required else "skip"),
        "on_decline": extra.pop("on_decline", "explain_once"),
        "ask_templates": extra.pop("ask_templates", [f"Qual é o seu {key}?", f"Me passa o {key}?"]),
        "invalid_templates": extra.pop("invalid_templates", ["Não deu certo ({erro}). Pode conferir?"]),
        "sensitive": extra.pop("sensitive", False),
        "maps_to": extra.pop("maps_to", "lead.fields"),
    }
    base.update(extra)
    return base


def intent(key: str, fields: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:
    fs = fields or []
    for i, f in enumerate(fs):
        f.setdefault("position", i)
        if f["position"] == 0 and i:
            f["position"] = i
    base = {
        "key": key,
        "name": extra.pop("name", key.capitalize()),
        "description": extra.pop("description", f"Intenção {key}"),
        "examples": extra.pop("examples", []),
        "priority": extra.pop("priority", 500),
        "is_default": extra.pop("is_default", False),
        "completion_criteria": extra.pop("completion_criteria", {"type": "required_fields"}),
        "allowed_tools": extra.pop("allowed_tools", []),
        "on_complete_actions": extra.pop("on_complete_actions", []),
        "handoff_rules": extra.pop(
            "handoff_rules", {"on_request": True, "on_urgency": True, "sector_id": None}
        ),
        "max_turns": extra.pop("max_turns", 0),
        "reply_mode": extra.pop("reply_mode", "always_generate"),
        "origin": "custom",
        "fields": fs,
    }
    base.update(extra)
    return base


def conversa(**extra: Any) -> dict[str, Any]:
    return intent(
        "conversa",
        [],
        priority=1000,
        is_default=extra.pop("is_default", True),
        completion_criteria={"type": "never"},
        **extra,
    )


def agendamento(**extra: Any) -> dict[str, Any]:
    return intent(
        "agendamento",
        [
            field(
                "horario",
                "slot",
                label="Horário",
                on_decline="end_intent",
                ask_templates=[
                    "Tenho {opcoes}. Qual fica melhor pra você?",
                    "Pode ser {opcoes}. Algum te serve?",
                ],
                invalid_templates=["Esse horário não está livre. Tenho {opcoes}, algum desses serve?"],
            ),
            field("email", "email", label="E-mail", on_decline="skip", maps_to="person.email"),
        ],
        priority=100,
        examples=["quero marcar", "tem horário?"],
        allowed_tools=extra.pop("allowed_tools", ["consultar_horarios"]),
        on_complete_actions=extra.pop(
            "on_complete_actions",
            [{"action": "book_slot", "args": {"calendar": "default", "invite_email": True}}],
        ),
        max_turns=extra.pop("max_turns", 10),
        **extra,
    )


def qualificacao(fields: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:
    return intent(
        "qualificacao",
        fields
        or [
            field("nome", "name", label="Nome", maps_to="lead.name"),
            field("cpf", "cpf", label="CPF", sensitive=True, max_attempts=2),
            field("empresa", "text", required=False, label="Empresa", on_decline="skip"),
        ],
        priority=500,
        is_default=extra.pop("is_default", True),
        **extra,
    )


def make_cfg(intents: list[dict[str, Any]] | None = None, **extra: Any) -> AgentConfig:
    data = {
        "version": extra.pop("version", 3),
        "schema_version": 1,
        "workspace_id": extra.pop("workspace_id", 7),
        "agent_id": extra.pop("agent_id", 5),
        "name": "Sofia",
        "objective": "Levar a pessoa a marcar a aula experimental.",
        "persona": "Você é a Sofia, da HideHigh. Fala de um jeito leve.",
        "company_summary": "- Empresa: HideHigh, escola de dança. Contato: contato@hidehigh.com.br",
        "capabilities": extra.pop(
            "capabilities",
            {
                "qualification": {"enabled": True, "criteria": ""},
                "scheduling": {"enabled": True, "invite_email": True, "calendar": "default"},
            },
        ),
        "handoff": {"sector_id": extra.pop("sector_id", None)},
        "intents": intents
        if intents is not None
        else [qualificacao(is_default=False), agendamento(), conversa()],
    }
    data.update(extra)
    return AgentConfig.model_validate(data)


def fresh(cfg: AgentConfig, **over: Any) -> dict[str, Any]:
    s = ensure_fields(cfg, empty_state(cfg))
    s.update(over)
    return s


def set_field(state: dict[str, Any], intent_key: str, field_key: str, **values: Any) -> dict[str, Any]:
    state["fields"][intent_key][field_key].update(values)
    return state


def sig(**kw: Any) -> Signals:
    kw.setdefault("text", "mensagem")
    kw.setdefault("now", NOW)
    kw.setdefault("tools_allowed", {"consultar_horarios"})
    return Signals(**kw)


def run(cfg: AgentConfig, state: dict[str, Any] | None = None, **kw: Any) -> Decision:
    """apply_turn + decide, como o grafo faz num turno."""
    s = state if state is not None else fresh(cfg)
    signals = sig(**kw)
    base, _ = apply_turn(cfg, s, signals)
    return decide(cfg, base, signals)


def raw_config(cfg: AgentConfig) -> dict[str, Any]:
    return cfg.model_dump(mode="json")
