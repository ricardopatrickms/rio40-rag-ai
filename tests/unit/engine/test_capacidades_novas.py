"""Fase 4 das capacidades: atualizar contato e lead, mover no funil e
consultar pedidos. O `understand` declara; o código confere. Sem IA.
"""

import pytest

from kontaty_ai.engine import capabilities, permissions, prompts
from tests.engine_factory import conversa, fresh, make_cfg, run

PERMS = {
    "actions": {
        "handoff": {"sector_id": None},
        "update_contact": {"fields": ["name", "email"]},
        "update_lead": {"fields": ["Cidade", "Orçamento"]},
        "place_in_pipeline": {"stage_ids": [21, 22]},
    },
    "tools": ["buscar_contato", "consultar_lead", "consultar_pedido"],
}
CAPS = {
    "contact_update": {"enabled": True, "fields": ["name", "email"]},
    "lead_update": {"enabled": True, "fields": ["Cidade", "Orçamento"]},
    "orders": {"enabled": True},
    "pipeline": {
        "enabled": True,
        "stage_ids": [21, 22],
        "stages": [
            {"id": 21, "name": "Proposta enviada", "pipeline": "Vendas"},
            {"id": 22, "name": "Negociação", "pipeline": "Vendas"},
            {"id": 23, "name": "Fechado", "pipeline": "Vendas"},
        ],
    },
}


def cfg_full(**over):
    return make_cfg(
        [conversa()], capabilities=over.pop("capabilities", CAPS), permissions=over.pop("permissions", PERMS)
    )


# O que o agente pode atualizar ---------------------------------------------------------


def test_alvos_de_atualizacao_e_etapas_permitidas():
    cfg = cfg_full()
    assert [t.code for t in capabilities.update_targets(cfg)] == [
        "contato_nome",
        "contato_email",
        "lead_cidade",
        "lead_orcamento",
    ]
    # A etapa 23 tem nome mas não está nas permissões: fica de fora.
    assert [s["id"] for s in capabilities.stage_targets(cfg)] == [21, 22]
    assert capabilities.orders_enabled(cfg)


def test_capacidade_desligada_ou_config_antiga_nao_tem_alvos():
    off = {**CAPS, "contact_update": {"enabled": False, "fields": ["email"]}, "orders": {"enabled": False}}
    cfg = cfg_full(capabilities=off)
    assert [t.code for t in capabilities.update_targets(cfg)] == ["lead_cidade", "lead_orcamento"]
    assert not capabilities.orders_enabled(cfg)
    old = make_cfg([conversa()], capabilities=CAPS)  # sem permissions
    assert capabilities.update_targets(old) == [] and capabilities.stage_targets(old) == []
    assert not capabilities.orders_enabled(old)


# Declaração conferida ---------------------------------------------------------------------


def test_atualizacoes_validas_viram_acoes_e_invalidas_sao_recusadas():
    cfg = cfg_full()
    state = fresh(cfg)
    actions, refused = capabilities.declared_actions(
        cfg,
        state,
        {"updates": {"contato_email": "Ana@Exemplo.com", "lead_cidade": "Curitiba", "contato_nome": "123"}},
    )
    assert [(a["name"], a["args"]) for a in actions] == [
        ("update_contact", {"field": "email", "value": "ana@exemplo.com"}),
        ("update_lead", {"label": "Cidade", "value": "Curitiba"}),
    ]
    assert [r["name"] for r in refused] == ["update_contact"]
    assert all(a["kind"] == "local" and not a["requires_result"] for a in actions)


def test_etapa_declarada_so_uma_vez_e_so_entre_as_permitidas():
    cfg = cfg_full()
    state = fresh(cfg)
    actions, _ = capabilities.declared_actions(cfg, state, {"move_to_stage": 22})
    assert actions[0]["name"] == "place_in_pipeline" and actions[0]["args"] == {
        "stage_id": 22,
        "source": "ai",
    }
    assert state["stage_moved"] == 22
    again, _ = capabilities.declared_actions(cfg, state, {"move_to_stage": 22})
    assert again == []
    _, refused = capabilities.declared_actions(cfg, state, {"move_to_stage": 23})
    assert refused == [{"name": "place_in_pipeline", "reason": "etapa fora das permitidas"}]


def test_turno_suspeito_nao_gera_acao():
    cfg = cfg_full()
    u = {"suspicious_injection": True, "updates": {"contato_email": "x@y.com"}, "move_to_stage": 21}
    assert capabilities.declared_actions(cfg, fresh(cfg), u) == ([], [])


@pytest.mark.parametrize(
    "action, reason",
    [
        ({"name": "update_contact", "args": {"field": "phone", "value": "1"}}, "dado fora dos permitidos"),
        ({"name": "update_lead", "args": {"label": "Renda", "value": "1"}}, "dado fora dos permitidos"),
        ({"name": "update_lead", "args": {"label": "Cidade", "value": "Recife"}}, None),
    ],
)
def test_permissao_confere_o_campo_atualizado(action, reason):
    assert permissions.check_action(cfg_full(), action) == reason


# understand ----------------------------------------------------------------------------------


def _inp(cfg):
    return prompts.UnderstandInput(
        intents=cfg.intents,
        fields=[],
        last_assistant=None,
        messages=["meu email mudou"],
        updates=capabilities.update_targets(cfg),
        stages=capabilities.stage_targets(cfg),
        orders=capabilities.orders_enabled(cfg),
    )


def test_understand_pede_atualizacoes_etapa_e_pedido_so_com_a_capacidade():
    cfg = cfg_full()
    inp = _inp(cfg)
    schema = prompts.understand_schema(inp)
    assert schema["properties"]["updates"]["items"]["properties"]["field"]["enum"] == [
        "contato_nome",
        "contato_email",
        "lead_cidade",
        "lead_orcamento",
    ]
    assert schema["properties"]["move_to_stage"]["enum"] == ["21", "22", "nenhuma"]
    assert "about_order" in schema["required"]
    system = prompts.understand_system(inp)
    assert "- 21: Proposta enviada (funil Vendas)" in system and "about_order" in system
    plain = make_cfg([conversa()])
    bare = prompts.understand_schema(_inp(plain))
    assert not {"updates", "move_to_stage", "about_order"} & set(bare["properties"])


def test_saida_do_understand_fora_do_esquema_e_descartada():
    inp = _inp(cfg_full())
    out = prompts.parse_understanding(
        {
            "updates": [
                {"field": "contato_email", "value": " ana@exemplo.com "},
                {"field": "inventado", "value": "x"},
                {"field": "lead_cidade", "value": "  "},
            ],
            "move_to_stage": "23",
            "about_order": True,
        },
        inp,
    )
    assert out["updates"] == {"contato_email": "ana@exemplo.com"}
    assert out["move_to_stage"] is None and out["about_order"] is True
    assert prompts.parse_understanding({"move_to_stage": "nenhuma"}, inp)["move_to_stage"] is None
    assert prompts.parse_understanding({"move_to_stage": "21"}, inp)["move_to_stage"] == 21


# Pedidos ----------------------------------------------------------------------------------


def test_pergunta_sobre_pedido_le_os_pedidos_uma_vez():
    cfg = cfg_full()
    tools = {"consultar_pedido"}
    d = run(cfg, about_order=True, asked_question=True, tools_allowed=tools)
    assert d.plan["kind"] == "read_tool" and d.plan["tool"] == "consultar_pedido"
    d2 = run(
        cfg, about_order=True, asked_question=True, tools_allowed=tools, tried_tools=["consultar_pedido"]
    )
    assert d2.plan["kind"] == "converse"
    # Sem a ferramenta no token, ou capacidade desligada: segue sem ler.
    assert run(cfg, about_order=True, tools_allowed=set()).plan["kind"] != "read_tool"
    off = cfg_full(capabilities={**CAPS, "orders": {"enabled": False}})
    assert run(off, about_order=True, tools_allowed=tools).plan["kind"] != "read_tool"


def _compose(**kw):
    cfg = cfg_full()
    return prompts.ComposeInput(
        cfg=cfg,
        state=fresh(cfg, replies=2),
        plan={"kind": "converse", "answer": True, "notes": []},
        history=[],
        messages=["cadê meu pedido?"],
        **kw,
    )


def test_pedidos_lidos_vao_ao_modelo_como_dado():
    orders = [
        {"number": "1043", "date": "01/12/2026", "status": "enviado", "total": 189.9, "items": ["Vela"]}
    ]
    b = prompts.compose_blocks(_compose(orders=orders))
    assert "Pedido 1043 · 01/12/2026 · situação: enviado · total: 189.9 · itens: Vela" in b["orders"]
    assert '<dados tipo="pedidos">' in b["orders"]
    assert "nenhum pedido encontrado" in prompts.compose_blocks(_compose(orders=[]))["orders"]
    assert "não foi possível consultar" in prompts.compose_blocks(_compose(orders_failed=True))["orders"]
    assert "orders" not in prompts.compose_blocks(_compose())
