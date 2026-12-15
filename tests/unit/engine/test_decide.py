"""A função `decide` (seção 11.4): cada regra, na ordem, e cada valor de
`on_decline` e `on_max_attempts`. Código puro: nada de rede."""

import pytest

from kontaty_ai.engine.decide import after_actions, apply_turn, decide
from kontaty_ai.engine.smalltalk import FAREWELL, GREETING
from kontaty_ai.engine.state import DECLINED, INVALID, PENDING, SKIPPED, VALID
from tests.engine_factory import (
    SLOTS,
    agendamento,
    conversa,
    field,
    fresh,
    intent,
    make_cfg,
    qualificacao,
    run,
    set_field,
    sig,
)

CPF_OK = "529.982.247-25"
CPF_BAD = "529.982.247-24"


def q_cfg(**kw):
    """Qualificação como intenção padrão (coleta a conversa inteira)."""
    return make_cfg([qualificacao(**kw), agendamento(), conversa(is_default=False)])


def one_field_cfg(f, *, required=True, **intent_kw):
    return make_cfg([intent("coleta", [f], is_default=True, **intent_kw), conversa(is_default=False)])


# 0. Antes das regras ------------------------------------------------------------------


def test_sem_mensagem_e_silent():
    d = run(make_cfg(), has_messages=False)
    assert d.plan["kind"] == "silent"


def test_sem_mensagem_nao_conta_turno():
    cfg = make_cfg()
    s = fresh(cfg)
    base, _ = apply_turn(cfg, s, sig(has_messages=False))
    assert base["turn_count"] == 0


@pytest.mark.parametrize("limit", ["generations", "tokens", "steps"])
def test_limite_estourado_e_handoff(limit):
    d = run(make_cfg(), limit=limit, wants_human=False)
    assert d.plan["kind"] == "handoff"
    assert d.plan["reason"] == f"limit:{limit}"
    assert d.plan["actions"][0]["name"] == "handoff"


def test_limite_ganha_do_spam():
    d = run(make_cfg(), limit="tokens", spam=True)
    assert d.plan["kind"] == "handoff"


def test_spam_antes_da_primeira_resposta_e_ignore():
    assert run(make_cfg(), spam=True).plan["kind"] == "ignore"


def test_spam_com_conversa_engajada_nao_ignora():
    assert run(make_cfg(), spam=True, engaged=True).plan["kind"] != "ignore"


def test_spam_depois_de_responder_nao_ignora():
    cfg = make_cfg()
    assert run(cfg, fresh(cfg, replies=2), spam=True).plan["kind"] != "ignore"


def test_despedida():
    d = run(make_cfg(), smalltalk=FAREWELL)
    assert d.plan["kind"] == "farewell"


def test_despedida_com_campo_pendente_nao_pergunta():
    cfg = q_cfg()
    d = run(cfg, fresh(cfg, replies=3), smalltalk=FAREWELL)
    assert d.plan["kind"] == "farewell"
    assert d.plan["field"] is None


# 1. Transferência ---------------------------------------------------------------------


def test_pedido_de_humano():
    d = run(make_cfg(), wants_human=True)
    assert d.plan["kind"] == "handoff" and d.plan["reason"] == "requested"


def test_pedido_de_humano_com_regra_desligada():
    cfg = make_cfg([conversa(handoff_rules={"on_request": False})])
    assert run(cfg, wants_human=True).plan["kind"] == "converse"


def test_urgencia_com_regra_ligada():
    d = run(make_cfg(), urgency=True)
    assert d.plan["kind"] == "handoff" and d.plan["reason"] == "urgency"


def test_urgencia_com_regra_desligada():
    cfg = make_cfg([conversa(handoff_rules={"on_request": True, "on_urgency": False})])
    assert run(cfg, urgency=True).plan["kind"] == "converse"


@pytest.mark.parametrize(
    "text, hit",
    [
        ("quero CANCELAR meu plano", True),
        ("Quero cancelár", True),
        ("cancelamento", False),
        ("tenho uma reclamação séria", True),
        ("tudo certo por aqui", False),
    ],
)
def test_palavra_chave(text, hit):
    cfg = make_cfg([conversa(handoff_rules={"on_request": True, "keywords": ["cancelar", "reclamacao"]})])
    d = run(cfg, text=text)
    assert (d.plan["kind"] == "handoff") is hit
    if hit:
        assert d.plan["reason"] == "keyword"


def test_setor_da_regra_da_intencao():
    cfg = make_cfg([conversa(handoff_rules={"on_request": True, "sector_id": 9})], sector_id=3)
    d = run(cfg, wants_human=True)
    assert d.plan["actions"][0]["args"] == {"sector_id": 9}


def test_setor_cai_no_do_agente():
    cfg = make_cfg([conversa()], sector_id=3)
    d = run(cfg, wants_human=True)
    assert d.plan["actions"][0]["args"] == {"sector_id": 3}


def test_pedido_de_humano_ganha_da_recusa():
    cfg = q_cfg()
    d = run(cfg, wants_human=True, declined=["nome"])
    assert d.plan["reason"] == "requested"


def test_pedido_de_humano_ganha_da_despedida_nao():
    # Despedida vem antes (sem understand não há sinal de humano).
    assert run(make_cfg(), smalltalk=FAREWELL, wants_human=True).plan["kind"] == "farewell"


@pytest.mark.parametrize("turns, max_turns", [(10, 10), (11, 10), (50, 0), (2, 1)])
def test_conversa_longa_nao_expulsa_para_humano(turns, max_turns):
    """Autonomia controlada: `max_turns` não transfere mais; a coleta segue."""
    cfg = make_cfg([qualificacao(max_turns=max_turns), conversa(is_default=False)])
    s = fresh(cfg, intent_turns={"qualificacao": turns - 1})
    d = run(cfg, s)
    assert d.plan["kind"] == "ask_field"


# Saudação -----------------------------------------------------------------------------


def test_saudacao_de_primeiro_contato_e_greet():
    d = run(q_cfg(), smalltalk=GREETING, first_contact=True)
    assert d.plan["kind"] == "greet"


def test_saudacao_no_meio_da_coleta_retoma_o_campo():
    cfg = q_cfg()
    d = run(cfg, fresh(cfg, replies=2), smalltalk=GREETING)
    assert d.plan["kind"] == "ask_field" and d.plan["field"] == "nome"
    assert "greeting" in d.plan["notes"]


def test_saudacao_sem_campo_pendente_e_greet():
    cfg = make_cfg([conversa()])
    assert run(cfg, fresh(cfg, replies=4), smalltalk=GREETING).plan["kind"] == "greet"


def test_saudacao_com_agenda_sem_horarios_nao_pede_horario():
    cfg = make_cfg([agendamento(is_default=True), conversa(is_default=False)])
    d = run(cfg, fresh(cfg, replies=2), smalltalk=GREETING)
    assert d.plan["kind"] == "greet"


def test_saudacao_nao_conta_turno_na_intencao():
    cfg = q_cfg()
    base, _ = apply_turn(cfg, fresh(cfg), sig(smalltalk=GREETING))
    assert base["intent_turns"] == {}


# 2. Recusa ----------------------------------------------------------------------------


def test_recusa_explain_once_primeira_vez_explica():
    cfg = q_cfg()
    d = run(cfg, declined=["nome"])
    assert d.plan["kind"] == "ask_field" and d.plan["explain"] is True and d.plan["field"] == "nome"
    st = d.state["fields"]["qualificacao"]["nome"]
    assert st["status"] == PENDING and st["explained"] is True


def test_recusa_explain_once_com_pergunta():
    d = run(q_cfg(), declined=["nome"], asked_question=True)
    assert d.plan["kind"] == "converse" and d.plan["explain"] is True and d.plan["field"] == "nome"


def test_recusa_explain_once_segunda_vez_transfere():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", explained=True)
    d = run(cfg, s, declined=["nome"])
    assert d.plan["kind"] == "handoff" and d.plan["reason"] == "declined_twice:nome"


def test_recusa_handoff():
    cfg = q_cfg(fields=[field("nome", "name", on_decline="handoff")])
    d = run(cfg, declined=["nome"])
    assert d.plan["kind"] == "handoff" and d.plan["reason"] == "declined:nome"


def test_recusa_end_intent_volta_para_a_padrao():
    cfg = make_cfg([agendamento(), conversa()])
    s = fresh(cfg, intent_stack=["conversa", "agendamento"])
    d = run(cfg, s, declined=["horario"], slots=SLOTS)
    assert d.plan["kind"] == "converse"
    assert "intent_ended:agendamento" in d.plan["notes"]
    assert d.state["intent_stack"] == ["conversa"]


def test_recusa_skip_em_obrigatorio_segue_sem_o_dado():
    cfg = make_cfg([agendamento(), conversa()])
    s = fresh(cfg, intent_stack=["conversa", "agendamento"])
    set_field(s, "agendamento", "horario", status=VALID, value=SLOTS[0]["start"])
    d = run(cfg, s, declined=["email"], slots=SLOTS)
    assert d.plan["kind"] == "propose_actions"
    assert d.state["fields"]["agendamento"]["email"]["status"] == SKIPPED
    assert d.plan["actions"][0]["args"]["invite_declined"] is True
    assert d.plan["actions"][0]["args"]["email"] is None


@pytest.mark.parametrize("on_decline", ["explain_once", "handoff", "end_intent", "skip"])
def test_recusa_de_opcional_sempre_pula(on_decline):
    f = field("empresa", "text", required=False, on_decline=on_decline)
    cfg = one_field_cfg(f)
    d = run(cfg, declined=["empresa"])
    assert d.state["fields"]["coleta"]["empresa"]["status"] == SKIPPED
    assert d.plan["kind"] == "confirm_completion"


@pytest.mark.parametrize(
    "on_decline, kind",
    [
        ("explain_once", "ask_field"),
        ("handoff", "handoff"),
        ("end_intent", "converse"),
        ("skip", "confirm_completion"),
    ],
)
def test_recusa_de_obrigatorio_por_on_decline(on_decline, kind):
    cfg = one_field_cfg(field("doc", "text", on_decline=on_decline))
    assert run(cfg, declined=["doc"]).plan["kind"] == kind


def test_recusa_de_campo_ja_valido_e_ignorada():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    d = run(cfg, s, declined=["nome"])
    assert d.state["fields"]["qualificacao"]["nome"]["status"] == VALID
    assert d.plan["field"] == "cpf"


def test_recusa_de_campo_de_outra_intencao_e_ignorada():
    cfg = q_cfg()
    d = run(cfg, declined=["horario"])
    assert d.plan["kind"] == "ask_field" and d.plan["field"] == "nome"


# 3. Tentativas esgotadas --------------------------------------------------------------


def test_invalido_abaixo_do_limite_pede_de_novo():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    d = run(cfg, s, values={"cpf": CPF_BAD})
    assert d.plan["kind"] == "reask_invalid" and d.plan["field"] == "cpf"
    assert "verificadores" in d.plan["error"]
    assert d.state["fields"]["qualificacao"]["cpf"]["attempts"] == 1


def test_invalido_no_limite_transfere():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    set_field(s, "qualificacao", "cpf", status=INVALID, attempts=1)
    d = run(cfg, s, values={"cpf": CPF_BAD})
    assert d.plan["kind"] == "handoff" and d.plan["reason"] == "max_attempts:cpf"


@pytest.mark.parametrize(
    "required, on_max, kind",
    [
        (True, "handoff", "handoff"),
        (True, "skip", "handoff"),
        (True, "end_intent", "converse"),
        (False, "handoff", "handoff"),
        (False, "skip", "confirm_completion"),
        (False, "end_intent", "converse"),
    ],
)
def test_on_max_attempts(required, on_max, kind):
    cfg = one_field_cfg(field("email", "email", required=required, max_attempts=2, on_max_attempts=on_max))
    s = set_field(fresh(cfg), "coleta", "email", status=INVALID, attempts=1)
    d = run(cfg, s, values={"email": "sem-arroba"})
    assert d.plan["kind"] == kind


@pytest.mark.parametrize("max_attempts", [1, 2, 3, 4, 5])
def test_tentativas_por_max_attempts(max_attempts):
    cfg = one_field_cfg(field("email", "email", max_attempts=max_attempts))
    s = fresh(cfg)
    for _ in range(max_attempts - 1):
        d = run(cfg, s, values={"email": "x"})
        assert d.plan["kind"] == "reask_invalid"
        s = d.state
    assert run(cfg, s, values={"email": "x"}).plan["kind"] == "handoff"


def test_skip_de_opcional_esgotado_segue_para_o_proximo():
    cfg = one_field_cfg(field("site", "url", required=False, max_attempts=1, on_max_attempts="skip"))
    cfg = make_cfg(
        [
            intent(
                "coleta",
                [
                    field("site", "url", required=False, max_attempts=1, on_max_attempts="skip"),
                    field("nome", "name", position=1),
                ],
                is_default=True,
            )
        ]
    )
    d = run(cfg, values={"site": "não tenho site nenhum"})
    assert d.state["fields"]["coleta"]["site"]["status"] == SKIPPED
    assert d.plan["kind"] == "ask_field" and d.plan["field"] == "nome"


# 4. Coleta ----------------------------------------------------------------------------


def test_pede_o_primeiro_campo_na_ordem():
    d = run(q_cfg())
    assert d.plan["kind"] == "ask_field" and d.plan["field"] == "nome"
    assert d.state["last_asked"] == {"intent": "qualificacao", "field": "nome"}


def test_valor_valido_avanca_para_o_proximo():
    d = run(q_cfg(), values={"nome": "Ana Souza"})
    assert d.state["fields"]["qualificacao"]["nome"]["status"] == VALID
    assert d.plan["field"] == "cpf"


def test_varios_valores_de_uma_vez():
    d = run(q_cfg(), values={"nome": "Ana", "cpf": CPF_OK, "empresa": "Padaria"})
    assert d.plan["kind"] == "confirm_completion"
    fs = d.state["fields"]["qualificacao"]
    assert fs["cpf"]["value"] == CPF_OK and fs["empresa"]["value"] == "Padaria"


def test_valor_invalido_pede_de_novo_com_motivo():
    d = run(q_cfg(), values={"nome": "4n4"})
    assert d.plan["kind"] == "reask_invalid" and d.plan["error"] == "nome não leva números"


def test_pergunta_no_meio_da_coleta_responde_e_retoma():
    d = run(q_cfg(), asked_question=True)
    # Responde; pedir o dado agora fica a critério do modelo (campo como próximo passo).
    assert d.plan["kind"] == "converse" and d.plan["field"] == "nome" and d.plan["answer"]
    assert d.plan["hold"] is False


def test_pergunta_com_valor_invalido_responde_e_mostra_erro():
    d = run(q_cfg(), asked_question=True, values={"nome": "1"})
    assert d.plan["kind"] == "converse" and d.plan["error"]


def test_campo_desconhecido_e_ignorado():
    d = run(q_cfg(), values={"inventado": "x"})
    assert d.plan["field"] == "nome"
    assert "inventado" not in d.state["fields"]["qualificacao"]


def test_correcao_valida_de_campo_ja_valido():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    d = run(cfg, s, values={"nome": "Ana Paula"})
    assert d.state["fields"]["qualificacao"]["nome"]["value"] == "Ana Paula"


def test_correcao_invalida_mantem_o_valido():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    d = run(cfg, s, values={"nome": "123"})
    st = d.state["fields"]["qualificacao"]["nome"]
    assert st["status"] == VALID and st["value"] == "Ana" and st["attempts"] == 0


def test_so_o_validador_poe_valid():
    d = run(q_cfg(), values={"cpf": "111.111.111-11"})
    assert d.state["fields"]["qualificacao"]["cpf"]["status"] == INVALID


def test_opcional_perguntado_e_nao_respondido_e_pulado():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    set_field(s, "qualificacao", "cpf", status=VALID, value=CPF_OK)
    s["last_asked"] = {"intent": "qualificacao", "field": "empresa"}
    d = run(cfg, s)
    assert d.state["fields"]["qualificacao"]["empresa"]["status"] == SKIPPED
    assert d.plan["kind"] == "confirm_completion"


def test_opcional_perguntado_com_pergunta_do_lead_nao_e_pulado():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    set_field(s, "qualificacao", "cpf", status=VALID, value=CPF_OK)
    s["last_asked"] = {"intent": "qualificacao", "field": "empresa"}
    d = run(cfg, s, asked_question=True)
    assert d.plan["kind"] == "converse" and d.plan["field"] == "empresa"
    assert d.state["fields"]["qualificacao"]["empresa"]["status"] != SKIPPED


def test_opcional_e_perguntado_antes_de_concluir():
    cfg = q_cfg()
    s = set_field(fresh(cfg), "qualificacao", "nome", status=VALID, value="Ana")
    d = run(cfg, s, values={"cpf": CPF_OK})
    assert d.plan["kind"] == "ask_field" and d.plan["field"] == "empresa"


def test_obrigatorio_nao_e_pulado_sem_resposta():
    cfg = q_cfg()
    s = fresh(cfg, last_asked={"intent": "qualificacao", "field": "nome"})
    d = run(cfg, s)
    assert d.state["fields"]["qualificacao"]["nome"]["status"] == PENDING
    assert d.plan["field"] == "nome"


# Horários (slot) ---------------------------------------------------------------------


def sched_state(cfg, **over):
    return fresh(cfg, intent_stack=["conversa", "agendamento"], **over)


def test_horario_sem_lista_le_a_agenda():
    cfg = make_cfg([agendamento(), conversa()])
    d = run(cfg, sched_state(cfg))
    assert d.plan["kind"] == "read_tool" and d.plan["tool"] == "consultar_horarios"


@pytest.mark.parametrize(
    "kw",
    [
        {"tools_allowed": set()},
        {"suspicious": True},
        {"reads_left": 0},
        {"tried_tools": ["consultar_horarios"]},
    ],
)
def test_horario_sem_lista_e_sem_leitura_transfere(kw):
    cfg = make_cfg([agendamento(), conversa()])
    d = run(cfg, sched_state(cfg), **kw)
    assert d.plan["kind"] == "handoff" and d.plan["reason"] == "no_slots"


def test_ferramenta_fora_da_intencao_nao_e_chamada():
    cfg = make_cfg([agendamento(allowed_tools=[]), conversa()])
    assert run(cfg, sched_state(cfg)).plan["reason"] == "no_slots"


def test_horario_com_lista_pede_o_horario():
    cfg = make_cfg([agendamento(), conversa()])
    d = run(cfg, sched_state(cfg), slots=SLOTS)
    assert d.plan["kind"] == "ask_field" and d.plan["field"] == "horario"


@pytest.mark.parametrize(
    "value, ok",
    [
        (SLOTS[0]["start"], True),
        ("2026-12-08T21:00:00+00:00", True),  # o mesmo instante em UTC
        ("terça-feira 08/12 às 18h00", True),
        ("2", True),
        ("2026-12-10T18:00:00-03:00", False),
        ("sábado de manhã", False),
    ],
)
def test_valor_de_horario(value, ok):
    cfg = make_cfg([agendamento(), conversa()])
    d = run(cfg, sched_state(cfg), slots=SLOTS, values={"horario": value})
    status = d.state["fields"]["agendamento"]["horario"]["status"]
    assert (status == VALID) is ok


def test_horario_oferecido_no_turno_anterior_vale():
    cfg = make_cfg([agendamento(), conversa()])
    s = sched_state(cfg, offered_slots=[SLOTS[1]["start"]])
    d = run(cfg, s, slots=[SLOTS[0]], values={"horario": SLOTS[1]["start"]})
    assert d.state["fields"]["agendamento"]["horario"]["value"] == SLOTS[1]["start"]


# Pilha de intenções -------------------------------------------------------------------


def test_intencao_detectada_e_empilhada():
    cfg = make_cfg()
    d = run(cfg, intent_key="agendamento", slots=SLOTS)
    assert d.state["intent_stack"] == ["conversa", "agendamento"]
    assert d.plan["intent"] == "agendamento"


def test_intencao_padrao_detectada_nao_empilha():
    cfg = make_cfg()
    s = sched_state(cfg)
    d = run(cfg, s, intent_key="conversa", slots=SLOTS)
    assert d.state["intent_stack"] == ["conversa", "agendamento"]


def test_intencao_concluida_nao_volta():
    cfg = make_cfg()
    s = fresh(cfg, completed=["agendamento"])
    d = run(cfg, s, intent_key="agendamento")
    assert d.state["intent_stack"] == ["conversa"]
    assert d.plan["kind"] == "converse"


def test_intencao_ja_na_pilha_vai_para_o_topo():
    cfg = make_cfg()
    s = fresh(cfg, intent_stack=["conversa", "agendamento", "qualificacao"])
    d = run(cfg, s, intent_key="agendamento", slots=SLOTS)
    assert d.state["intent_stack"] == ["conversa", "qualificacao", "agendamento"]


def test_intencao_desconhecida_e_ignorada():
    cfg = make_cfg()
    d = run(cfg, intent_key="inventada")
    assert d.state["intent_stack"] == ["conversa"]


def test_turnos_contados_na_intencao_ativa():
    cfg = make_cfg()
    d = run(cfg, intent_key="agendamento", slots=SLOTS)
    assert d.state["intent_turns"] == {"agendamento": 1}


def test_valor_vai_para_a_intencao_dona_do_campo_na_pilha():
    cfg = make_cfg()
    s = fresh(cfg, intent_stack=["conversa", "qualificacao", "agendamento"])
    d = run(cfg, s, slots=SLOTS, values={"nome": "Ana"})
    assert d.state["fields"]["qualificacao"]["nome"]["status"] == VALID


def test_sem_intencao_ativa_conversa():
    d = run(make_cfg([conversa()]))
    assert d.plan["kind"] == "converse" and not d.plan["answer"]


def test_sem_intencao_ativa_com_pergunta_responde():
    d = run(make_cfg([conversa()]), asked_question=True)
    assert d.plan["kind"] == "converse" and d.plan["answer"]


def test_config_sem_intencoes_conversa():
    d = run(make_cfg([]))
    assert d.plan["kind"] == "converse"


# 5. Conclusão -------------------------------------------------------------------------


def test_conclusao_simples():
    cfg = q_cfg()
    d = run(cfg, values={"nome": "Ana", "cpf": CPF_OK}, declined=["empresa"])
    assert d.plan["kind"] == "confirm_completion"
    assert d.state["completed"] == ["qualificacao"]


def test_conclusao_tira_da_pilha_e_volta_a_padrao():
    cfg = make_cfg()
    s = sched_state(cfg)
    d = run(cfg, s, slots=SLOTS, values={"horario": SLOTS[0]["start"], "email": "ana@x.com"})
    assert d.state["intent_stack"] == ["conversa"]
    assert d.state["last_asked"] is None


def test_book_slot_propoe_acao_com_resultado():
    cfg = make_cfg()
    d = run(cfg, sched_state(cfg), slots=SLOTS, values={"horario": SLOTS[0]["start"], "email": "Ana@X.com"})
    assert d.plan["kind"] == "propose_actions"
    (a,) = d.plan["actions"]
    assert a == {
        "name": "book_slot",
        "args": {
            "slot_start": SLOTS[0]["start"],
            "email": "ana@x.com",
            "invite_declined": False,
            "calendar": "default",
        },
        "kind": "external",
        "requires_result": True,
    }


def test_nunca_conclui_sem_obrigatorio():
    cfg = make_cfg()
    d = run(cfg, sched_state(cfg), slots=SLOTS, values={"email": "ana@x.com"})
    assert d.plan["kind"] == "ask_field" and d.plan["field"] == "horario"
    assert "agendamento" not in d.state["completed"]


def qual_cfg(actions):
    return make_cfg(
        [
            intent("qualificacao", [field("nome", "name")], is_default=True, on_complete_actions=actions),
            conversa(is_default=False),
        ]
    )


@pytest.mark.parametrize(
    "decision, only_if, emitted",
    [
        ("qualificado", "qualified", True),
        (None, "qualified", False),
        ("desqualificado", "qualified", False),
        (None, None, True),
    ],
)
def test_place_in_pipeline(decision, only_if, emitted):
    args = {"stage_id": 44}
    if only_if:
        args["only_if"] = only_if
    cfg = qual_cfg(
        [
            {"action": "qualify", "args": {"criteria": "tem empresa"}},
            {"action": "place_in_pipeline", "args": args},
        ]
    )
    d = run(cfg, values={"nome": "Ana"}, qualification=decision)
    names = [a["name"] for a in d.plan["actions"]]
    assert ("place_in_pipeline" in names) is emitted
    if emitted:
        assert d.plan["actions"][0]["args"] == {"stage_id": 44}


def test_qualificacao_so_na_conclusao():
    cfg = make_cfg(
        [
            intent(
                "qualificacao",
                [field("nome", "name"), field("cpf", "cpf", position=1)],
                is_default=True,
                on_complete_actions=[{"action": "qualify", "args": {"criteria": "x"}}],
            )
        ]
    )
    d = run(cfg, values={"nome": "Ana"}, qualification="qualificado")
    assert d.state["qualification"] == "indefinido"
    d = run(cfg, d.state, values={"cpf": CPF_OK}, qualification="qualificado", qualification_reason="ok")
    assert d.state["qualification"] == "qualificado"
    assert d.state["qualification_reason"] == "ok"


def test_claramente_fora_do_criterio_desqualifica_a_qualquer_momento():
    cfg = qual_cfg([{"action": "qualify", "args": {"criteria": "x"}}])
    base, _ = apply_turn(
        cfg, fresh(cfg), sig(qualification="desqualificado", qualification_reason="sem verba")
    )
    assert base["qualification"] == "desqualificado"


def test_desqualificado_sem_qualify_nao_muda():
    cfg = qual_cfg([])
    base, _ = apply_turn(cfg, fresh(cfg), sig(qualification="desqualificado"))
    assert base["qualification"] == "indefinido"


@pytest.mark.parametrize(
    "action, args, expected",
    [
        ("add_tag", {"tag": "lead-quente"}, {"tag": "lead-quente"}),
        ("send_attachment", {"material_id": 14}, {"material_id": 14}),
        ("handoff", {"sector_id": 2}, {"sector_id": 2}),
    ],
)
def test_acoes_locais_da_conclusao(action, args, expected):
    cfg = qual_cfg([{"action": action, "args": args}])
    d = run(cfg, values={"nome": "Ana"})
    (a,) = d.plan["actions"]
    assert a["name"] == action and a["args"] == expected and a["kind"] == "local"
    assert a["requires_result"] is False
    assert d.plan["kind"] == "confirm_completion"
    assert bool(d.plan.get("handoff")) is (action == "handoff")


def test_conclusao_com_pergunta_responde_tambem():
    d = run(qual_cfg([]), values={"nome": "Ana"}, asked_question=True)
    assert d.plan["kind"] == "confirm_completion" and d.plan["answer"]


def test_suspeita_de_injecao_nao_conclui():
    d = run(qual_cfg([{"action": "add_tag", "args": {"tag": "x"}}]), values={"nome": "Ana"}, suspicious=True)
    assert d.plan["kind"] == "converse" and d.plan["actions"] == []
    assert "suspicious" in d.plan["notes"]
    assert d.state["completed"] == []


def test_intencao_never_com_campos_conversa_depois_de_coletar():
    cfg = make_cfg(
        [intent("conversa", [field("nome", "name")], is_default=True, completion_criteria={"type": "never"})]
    )
    d = run(cfg, values={"nome": "Ana"})
    assert d.plan["kind"] == "converse"


def tool_cfg(allowed=("consultar_pedido",)):
    return make_cfg(
        [
            intent(
                "pedido",
                [field("cpf", "cpf")],
                is_default=True,
                allowed_tools=list(allowed),
                completion_criteria={"type": "tool_success", "tool": "consultar_pedido"},
            )
        ]
    )


def test_tool_success_le_a_ferramenta():
    d = run(tool_cfg(), values={"cpf": CPF_OK}, tools_allowed={"consultar_pedido"})
    assert d.plan["kind"] == "read_tool" and d.plan["tool"] == "consultar_pedido"


def test_tool_success_conclui_com_sucesso():
    d = run(
        tool_cfg(),
        values={"cpf": CPF_OK},
        tools_allowed={"consultar_pedido"},
        tool_ok={"consultar_pedido": True},
    )
    assert d.plan["kind"] == "confirm_completion"


def test_tool_success_com_falha_transfere():
    d = run(
        tool_cfg(),
        values={"cpf": CPF_OK},
        tools_allowed={"consultar_pedido"},
        tool_ok={"consultar_pedido": False},
    )
    assert d.plan["kind"] == "handoff" and d.plan["reason"] == "tool_failed"


def test_tool_success_sem_permissao_transfere():
    d = run(tool_cfg(allowed=()), values={"cpf": CPF_OK}, tools_allowed={"consultar_pedido"})
    assert d.plan["reason"] == "tool_unavailable"


def test_decide_e_pura_nao_muda_a_entrada():
    cfg = q_cfg()
    s = fresh(cfg)
    snapshot = repr(s)
    signals = sig(values={"nome": "Ana"}, declined=["cpf"])
    base, _ = apply_turn(cfg, s, signals)
    base_snapshot = repr(base)
    decide(cfg, base, signals)
    decide(cfg, base, signals)
    assert repr(s) == snapshot and repr(base) == base_snapshot


def test_decide_repetida_da_o_mesmo_plano():
    cfg = q_cfg()
    signals = sig(values={"nome": "Ana"})
    base, _ = apply_turn(cfg, fresh(cfg), signals)
    assert decide(cfg, base, signals).plan == decide(cfg, base, signals).plan


def test_recusa_marca_declined_no_apply():
    cfg = q_cfg()
    base, applied = apply_turn(cfg, fresh(cfg), sig(declined=["nome"]))
    assert base["fields"]["qualificacao"]["nome"]["status"] == DECLINED
    assert applied["declined"] == ["nome"]


def test_valor_e_recusa_do_mesmo_campo_vale_o_valor():
    cfg = q_cfg()
    base, applied = apply_turn(cfg, fresh(cfg), sig(values={"nome": "Ana"}, declined=["nome"]))
    assert base["fields"]["qualificacao"]["nome"]["status"] == VALID


# Resultado das ações (resume) ---------------------------------------------------------


def proposed(cfg):
    d = run(cfg, sched_state(cfg), slots=SLOTS, values={"horario": SLOTS[0]["start"], "email": "ana@x.com"})
    plan = dict(d.plan)
    plan["actions"] = [{**a, "idempotency_key": f"t1:{a['name']}:0"} for a in plan["actions"]]
    plan["actions"].append(
        {
            "name": "add_tag",
            "args": {"tag": "x"},
            "kind": "local",
            "requires_result": False,
            "idempotency_key": "t1:add_tag:0",
        }
    )
    return d.state, plan


def test_book_slot_com_sucesso_confirma():
    cfg = make_cfg()
    state, plan = proposed(cfg)
    res = [
        {
            "idempotency_key": "t1:book_slot:0",
            "status": "succeeded",
            "result": {"booked_at": SLOTS[0]["start"]},
        }
    ]
    d = after_actions(cfg, state, plan, res, None)
    assert d.plan["kind"] == "confirm_completion" and "booked" in d.plan["notes"]
    assert d.state["booked_at"] == SLOTS[0]["start"]
    assert [a["name"] for a in d.plan["actions"]] == ["add_tag"]


def test_slot_taken_volta_para_o_horario_com_novas_opcoes():
    cfg = make_cfg()
    state, plan = proposed(cfg)
    res = [{"idempotency_key": "t1:book_slot:0", "status": "failed", "result": {"error_code": "slot_taken"}}]
    d = after_actions(cfg, state, plan, res, [SLOTS[1]])
    assert d.plan["kind"] == "reask_invalid" and d.plan["field"] == "horario"
    assert "agendamento" not in d.state["completed"]
    assert d.state["intent_stack"][-1] == "agendamento"
    assert d.state["fields"]["agendamento"]["horario"]["status"] == INVALID
    assert d.state["offered_slots"] == [SLOTS[1]["start"]]
    assert d.plan["actions"] == []


def test_slot_taken_sem_novos_horarios_transfere():
    cfg = make_cfg()
    state, plan = proposed(cfg)
    res = [{"idempotency_key": "t1:book_slot:0", "status": "failed", "result": {"error_code": "slot_taken"}}]
    d = after_actions(cfg, state, plan, res, [])
    assert d.plan["kind"] == "handoff"


@pytest.mark.parametrize(
    "results",
    [
        [],
        [
            {
                "idempotency_key": "t1:book_slot:0",
                "status": "failed",
                "result": {"error_code": "calendar_down"},
            }
        ],
    ],
)
def test_outra_falha_da_acao_transfere_com_aviso(results):
    cfg = make_cfg()
    state, plan = proposed(cfg)
    d = after_actions(cfg, state, plan, results, SLOTS)
    assert d.plan["kind"] == "handoff" and d.plan["reason"].startswith("action_failed")
    assert d.plan["actions"][0]["name"] == "handoff"


def test_duvida_antes_de_seguir_responde_e_guarda_o_campo():
    """'Antes disso, como funciona?' no meio do agendamento: responde só a dúvida."""
    from tests.engine_factory import SLOTS, agendamento, conversa, fresh, make_cfg, run

    cfg = make_cfg([agendamento(), conversa()])
    state = fresh(cfg, intent_stack=["conversa", "agendamento"])
    d = run(cfg, state, asked_question=True, defer_step=True, intent_key="agendamento")
    assert d.plan["kind"] == "converse" and d.plan["field"] == "horario" and d.plan["hold"] is True
    # Pergunta comum no meio continua respondendo e retomando.
    d2 = run(
        cfg,
        fresh(cfg, intent_stack=["conversa", "agendamento"]),
        asked_question=True,
        intent_key="agendamento",
        slots=SLOTS,
    )
    assert d2.plan["kind"] == "converse" and d2.plan["hold"] is False


def test_adiar_nao_le_a_agenda_nem_transfere_sem_horarios():
    from tests.engine_factory import agendamento, conversa, fresh, make_cfg, run

    cfg = make_cfg([agendamento(), conversa()])
    d = run(
        cfg,
        fresh(cfg, intent_stack=["conversa", "agendamento"]),
        asked_question=True,
        defer_step=True,
        intent_key="agendamento",
        slots=[],
    )
    assert d.plan["kind"] == "converse" and d.plan["hold"] is True


# Conversa livre desligada ----------------------------------------------------------------


def _scoped_cfg(**caps):
    """Só as intenções configuradas: conversa padrão + uma intenção de problema."""
    return make_cfg(
        [
            intent("reclamacao", [field("relato", "text", True)], priority=10),
            conversa(),
        ],
        capabilities={"conversation": {"enabled": False, **caps}},
    )


def test_conversa_desligada_fora_do_escopo_vai_para_equipe_sem_resposta():
    d = run(_scoped_cfg(), text="vocês têm perfume floral?")
    assert d.plan["kind"] == "handoff"
    assert d.plan["reason"] == "out_of_scope"
    assert d.plan["actions"][0]["name"] == "handoff"


def test_conversa_desligada_saudacao_sozinha_espera():
    d = run(_scoped_cfg(), smalltalk=GREETING, text="oi")
    assert d.plan["kind"] == "silent"


def test_conversa_desligada_intencao_configurada_segue_normal():
    cfg = _scoped_cfg()
    s = fresh(cfg, intent_stack=["conversa", "reclamacao"])
    d = run(cfg, s, text="meu pedido chegou quebrado")
    assert d.plan["kind"] == "ask_field"
    assert d.plan["intent"] == "reclamacao"


def test_conversa_ligada_e_o_padrao():
    d = run(make_cfg([conversa()]), text="vocês têm perfume floral?")
    assert d.plan["kind"] != "handoff"


def test_conversa_desligada_com_qualificacao_padrao_segue_o_fluxo():
    cfg = make_cfg(
        [qualificacao(), conversa(is_default=False)],
        capabilities={"conversation": {"enabled": False}, "qualification": {"enabled": True}},
    )
    assert run(cfg, text="quero saber mais").plan["kind"] != "handoff"
