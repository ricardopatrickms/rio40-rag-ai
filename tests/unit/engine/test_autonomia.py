"""Fase 3 das capacidades: permissões conferidas pelo código e autonomia
controlada (situação do turno, o modelo declara o dado que pediu).

Genérico: empresas fictícias, sem chamada de IA.
"""

import pytest

from kontaty_ai.engine import graph, permissions, prompts
from kontaty_ai.engine.guard import GuardContext, cited_slots, guard_output
from tests.engine_factory import SLOTS, agendamento, conversa, fresh, make_cfg, qualificacao, run, set_field
from tests.unit.engine.test_prompts import MATERIALS, blocks, compose_input

PERMS = {
    "actions": {
        "handoff": {"sector_id": 3},
        "place_in_pipeline": {"stage_ids": [10]},
        "add_tag": {"tags": ["vip"]},
        "book_slot": {"calendar": "default", "invite_email": False},
    },
    "tools": ["consultar_lead"],
}

FORCING = ["Uma pergunta só", "qual fica melhor", "rumo ao objetivo", "O que mais"]


# Permissões --------------------------------------------------------------------------


def test_permissoes_do_php_com_lista_vazia_valem_objeto_vazio():
    cfg = make_cfg(permissions={"actions": [], "tools": []})
    assert cfg.permissions is not None
    assert cfg.permissions.actions == {} and cfg.permissions.tools == []


def test_config_sem_permissoes_vale_o_que_as_intencoes_pedem():
    cfg = make_cfg()
    assert cfg.permissions is None
    kept, blocked = permissions.filter_actions(cfg, [{"name": "add_tag", "args": {"tag": "qualquer"}}])
    assert len(kept) == 1 and blocked == []
    assert permissions.tool_allowed(cfg, "consultar_horarios") and permissions.attachments_allowed(cfg)


def test_acao_fora_das_permissoes_nao_sai():
    cfg = make_cfg(permissions=PERMS)
    actions = [
        {"name": "place_in_pipeline", "args": {"stage_id": 10}},
        {"name": "place_in_pipeline", "args": {"stage_id": 99}},
        {"name": "add_tag", "args": {"tag": "vip"}},
        {"name": "add_tag", "args": {"tag": "outra"}},
        {"name": "update_contact", "args": {"field": "email"}},
        {"name": "send_attachment", "args": {"material_id": 14}},
    ]
    kept, blocked = permissions.filter_actions(cfg, actions)
    assert [(a["name"], a["args"]) for a in kept] == [
        ("place_in_pipeline", {"stage_id": 10}),
        ("add_tag", {"tag": "vip"}),
    ]
    assert [b["reason"] for b in blocked] == [
        "etapa fora das permitidas",
        "etiqueta fora das permitidas",
        "capacidade desligada",
        "capacidade desligada",
    ]


def test_transferir_para_humano_e_sempre_permitido():
    cfg = make_cfg(permissions={"actions": {}, "tools": []})
    kept, blocked = permissions.filter_actions(cfg, [{"name": "handoff", "args": {"sector_id": None}}])
    assert len(kept) == 1 and blocked == []


@pytest.mark.parametrize("tools, kind", [([], "handoff"), (["consultar_horarios"], "read_tool")])
def test_leitura_da_agenda_respeita_as_ferramentas_liberadas(tools, kind):
    cfg = make_cfg([agendamento(), conversa()], permissions={"actions": {"book_slot": {}}, "tools": tools})
    d = run(cfg, fresh(cfg, intent_stack=["conversa", "agendamento"]), intent_key="agendamento", slots=[])
    assert d.plan["kind"] == kind


def test_sem_permissao_de_arquivo_nao_oferece_anexo():
    cfg = make_cfg([conversa()], permissions={"actions": {"handoff": {}}, "tools": []})
    b = blocks(
        compose_input("converse", cfg, plan={"answer": True}, materials=MATERIALS, needs_material=True)
    )
    assert "materials" in b and "attachments" not in b
    ctx = graph._guard_context(cfg, {"context": {}}, fresh(cfg), {"materials": MATERIALS})
    assert ctx.allowed_attachments == set()


# Situação do turno, sem frases que forçam pergunta --------------------------------------


def _system(inp: prompts.ComposeInput) -> str:
    return "\n".join(v for k, v in prompts.compose_blocks(inp).items() if k != "history")


@pytest.mark.parametrize(
    "kind, plan",
    [
        ("greet", {}),
        ("ask_field", {"intent": "agendamento", "field": "horario"}),
        ("converse", {"answer": True}),
        ("converse", {}),
        ("converse", {"intent": "qualificacao", "field": "nome", "answer": True}),
        ("converse", {"intent": "agendamento", "field": "horario", "answer": True, "hold": True}),
    ],
)
def test_nenhuma_instrucao_forca_pergunta_ou_convite(kind, plan):
    system = _system(compose_input(kind, plan=plan, slots=SLOTS, replies=3))
    assert not [p for p in FORCING if p in system]
    assert "nem toda mensagem precisa terminar em pergunta" in system
    assert "Tamanho proporcional" in system


def test_converse_com_dado_pendente_deixa_o_modelo_decidir_e_declarar():
    inp = compose_input("converse", plan={"intent": "qualificacao", "field": "nome", "answer": True})
    b = blocks(inp)
    assert "Você decide se é hora de pedir" in b["plan"]
    assert "- [nome] Nome: pendente ← próximo passo, se couber" in b["fields"]
    assert "asked_field" in b["fields"]
    assert "asked_field" in prompts.compose_schema(inp)["required"]


def test_sem_dado_em_jogo_nao_pede_declaracao():
    inp = compose_input("converse", plan={"answer": True})
    assert "asked_field" not in prompts.compose_schema(inp)["properties"]
    hold = compose_input("converse", plan={"intent": "agendamento", "field": "horario", "hold": True})
    assert "asked_field" not in prompts.compose_schema(hold)["properties"]
    assert "fields" not in blocks(hold)


def test_pedido_de_especialista_como_servico_nao_e_pedido_de_humano():
    assert "NÃO é wants_human" in prompts.SIGNALS_RULES
    assert prompts.UNDERSTAND_VERSION == "agent_understand@4"


# Horários já oferecidos ------------------------------------------------------------------


def test_horarios_ja_citados_vao_para_o_fim_e_marcados():
    cfg = make_cfg()
    state = fresh(cfg, replies=3, slots_mentioned=[SLOTS[0]["start"]])
    b = blocks(
        compose_input(
            "ask_field", cfg, state=state, plan={"intent": "agendamento", "field": "horario"}, slots=SLOTS
        )
    )
    lines = b["slots"].splitlines()
    assert lines[1] == f"- {SLOTS[1]['label']}"
    assert lines[2] == f"- {SLOTS[0]['label']} (já oferecido antes)"
    assert "ofereça outros em vez de repetir" in b["slots"]


def test_horarios_citados_pela_resposta():
    assert cited_slots(f"Tenho {SLOTS[1]['label']}, serve?", SLOTS) == [SLOTS[1]["start"]]
    assert cited_slots("Pode ser terça às 18h?", SLOTS) == [SLOTS[0]["start"]]
    assert cited_slots("Pode ser 08/12 às 10h?", SLOTS) == []
    assert cited_slots("A aula dura 1h com o professor.", SLOTS) == []


# Guarda de horário em qualquer plano ------------------------------------------------------


def test_horario_dos_textos_da_empresa_vale():
    ctx = GuardContext(about_schedule=True, slots=SLOTS, company_texts=["Atendemos das 9h às 19h."])
    assert guard_output("Atendemos das 9h às 19h, pode vir!", None, ctx) == []
    assert guard_output("Posso te encaixar às 15h.", None, ctx) == [
        "citou um horário que não está na lista de horários livres"
    ]


def test_agente_que_agenda_confere_horario_mesmo_sem_bloco_de_horarios():
    cfg = make_cfg([agendamento(), conversa()])
    thread = fresh(cfg, offered_slots=[SLOTS[0]["start"]])
    ctx = graph._guard_context(cfg, {"context": {}}, thread, {"plan": {"kind": "converse"}})
    assert ctx.about_schedule is True
    assert guard_output("Combinado, terça às 18h então?", None, ctx) == []
    assert guard_output("Que tal amanhã às 15h?", None, ctx) != []
    no_sched = make_cfg([conversa()], capabilities={"scheduling": {"enabled": False}})
    ctx2 = graph._guard_context(no_sched, {"context": {}}, fresh(no_sched), {"plan": {"kind": "converse"}})
    assert ctx2.about_schedule is False


# O modelo declara o dado que pediu; o código confere ----------------------------------------


def _q():
    cfg = make_cfg([qualificacao(), conversa(is_default=False)])
    return cfg, fresh(cfg)


CONVERSE = {"kind": "converse", "intent": "qualificacao", "field": "nome", "answer": True}


@pytest.mark.parametrize(
    "declared, expected",
    [("nome", "nome"), ("cpf", "cpf"), ("", None), ("inventado", None), (None, None)],
)
def test_dado_declarado_no_converse(declared, expected):
    cfg, thread = _q()
    reply = {"text": "x", "source": "generated", "asked_field": declared}
    assert graph._asked_field(cfg, thread, CONVERSE, reply) == expected


def test_dado_ja_valido_nao_conta_como_pedido():
    cfg, thread = _q()
    set_field(thread, "qualificacao", "nome", status="valid", value="Ana")
    reply = {"text": "x", "source": "generated", "asked_field": "nome"}
    assert graph._asked_field(cfg, thread, CONVERSE, reply) is None


def test_resposta_pronta_do_pedir_campo_conta_o_campo_do_plano():
    cfg, thread = _q()
    plan = {"kind": "ask_field", "intent": "qualificacao", "field": "nome"}
    assert graph._asked_field(cfg, thread, plan, {"text": "x", "source": "template"}) == "nome"
    hold = {**CONVERSE, "hold": True}
    assert (
        graph._asked_field(cfg, thread, hold, {"text": "x", "source": "generated", "asked_field": None})
        is None
    )
