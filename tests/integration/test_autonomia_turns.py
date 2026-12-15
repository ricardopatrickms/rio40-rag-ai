"""Fase 3 das capacidades, no turno inteiro (Gemini falso, sem IA de verdade).

Pela simulação: ela devolve o estado (`state_blob`) e o `debug`.
Genérico: empresas fictícias.
"""

# ruff: noqa: F811
import json

from tests.engine_factory import SLOTS, agendamento, conversa, field, make_cfg, qualificacao
from tests.fake_gemini import text_response
from tests.integration.test_agent_turns import body, compose, make_api, understand  # noqa: F401

HISTORY = [
    {"role": "user", "text": "oi"},
    {"role": "assistant", "text": "Oi! Como posso te ajudar?"},
]


def declared(reply, asked_field):
    return text_response(json.dumps({"reply": reply, "attachment_id": 0, "asked_field": asked_field}))


def simulate(api, cfg, text, **kw):
    sim = body(text, cfg=cfg, history=HISTORY, **kw)
    sim.pop("turn_id")
    r = api.call("POST", "/v1/simulations/turns", sim)
    assert r.status_code == 200, r.text
    return r.json()


def q_cfg():
    return make_cfg([qualificacao(), conversa(is_default=False)])


def test_modelo_decide_nao_pedir_o_dado_e_o_estado_registra(make_api):
    cfg = q_cfg()
    api = make_api(cfg)
    api.gemini.queue += [
        understand(intent_key="qualificacao", asked_question=True),
        declared("Funciona assim: você conta o que precisa e a gente monta a proposta.", ""),
    ]
    r = simulate(api, cfg, "como funciona?")
    assert r["plan"] == "converse" and r["context"]["asked_field"] is None
    schema = api.gemini.bodies[-1]["generationConfig"]["responseSchema"]
    assert "asked_field" in schema["required"]
    assert r["state_blob"]["last_asked"] is None
    assert r["state_blob"]["fields"]["qualificacao"]["nome"]["asks"] == 0


def test_modelo_pede_o_dado_e_o_estado_registra(make_api):
    cfg = q_cfg()
    api = make_api(cfg)
    api.gemini.queue += [
        understand(intent_key="qualificacao", asked_question=True),
        declared("Te explico, sim! Antes, como posso te chamar?", "nome"),
    ]
    r = simulate(api, cfg, "como funciona?")
    assert r["context"]["asked_field"] == "nome"
    assert r["state_blob"]["last_asked"]["field"] == "nome"
    assert r["state_blob"]["fields"]["qualificacao"]["nome"]["asks"] == 1


def test_horario_fora_da_lista_e_recusado_mesmo_conversando(make_api):
    """Achado da baseline: no `converse` o horário inventado passava."""
    cfg = make_cfg([agendamento(), conversa()])
    api = make_api(cfg)
    api.gemini.queue += [
        understand(),
        compose("Que tal amanhã às 15h?"),
        compose("Quando quiser, é só me dizer que vejo os horários."),
    ]
    r = simulate(api, cfg, "legal, gostei", context={"slots": SLOTS})
    assert r["plan"] == "converse"
    assert r["debug"]["guard_failures"] == [["citou um horário que não está na lista de horários livres"]]
    assert r["reply"]["text"].startswith("Quando quiser")


def test_acao_fora_das_permissoes_nao_sai(make_api):
    # Só o nome é obrigatório aqui: um valor conclui a intenção.
    cfg = make_cfg(
        [
            qualificacao(
                fields=[field("nome", "name", label="Nome")],
                on_complete_actions=[{"action": "add_tag", "args": {"tag": "quente"}}],
            ),
            conversa(is_default=False),
        ],
        permissions={"actions": {"handoff": {}}, "tools": []},
    )
    api = make_api(cfg)
    api.gemini.queue += [
        understand(intent_key="qualificacao", values=[{"field": "nome", "value": "Ana Souza"}]),
        compose("Obrigado, Ana!"),
    ]
    r = simulate(api, cfg, "Ana Souza")
    assert r["plan"] == "confirm_completion"
    assert r["actions"] == []
    assert r["context"]["blocked_actions"] == [{"name": "add_tag", "reason": "capacidade desligada"}]
