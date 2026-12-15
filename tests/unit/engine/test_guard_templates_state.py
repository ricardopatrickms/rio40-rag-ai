"""Checagem da saída, respostas por modelo e estado da thread (reidratação,
mudança de versão da config)."""

import pytest

from kontaty_ai.engine.decide import _plan
from kontaty_ai.engine.guard import GuardContext, guard_output
from kontaty_ai.engine.state import VALID, ensure_fields, public_view, rehydrate, remember_reply, summary
from kontaty_ai.engine.templates import render_template
from kontaty_ai.engine.text import join_options, normalize_key, reply_hash
from tests.engine_factory import SLOTS, agendamento, conversa, field, fresh, intent, make_cfg, qualificacao

# guard_output ---------------------------------------------------------------------------


def ctx(**kw):
    base = {
        "allowed_attachments": {14},
        "slots": SLOTS,
        "lead_texts": ["meu email é ana@x.com", "(11) 98765-4321", "529.982.247-25"],
        "company_texts": ["Contato: contato@hidehigh.com.br, (21) 3333-4444"],
    }
    base.update(kw)
    return GuardContext(**base)


def test_resposta_boa_passa():
    assert guard_output("Tenho terça às 18h. Fica bom?", 14, ctx(about_schedule=True)) == []


@pytest.mark.parametrize("reply", [None, "", "   ", 42])
def test_resposta_vazia_ou_fora_do_esquema(reply):
    assert guard_output(reply, None, ctx()) == ["resposta vazia ou fora do esquema"]


@pytest.mark.parametrize("att, ok", [(0, True), (None, True), (14, True), (99, False), ("x", False)])
def test_anexo_so_da_lista(att, ok):
    assert (guard_output("Segue o arquivo.", att, ctx()) == []) is ok


@pytest.mark.parametrize(
    "reply, ok",
    [
        ("Pode ser terça 08/12 às 18h00?", True),
        ("Tenho quarta às 10h.", True),
        ("Tenho quinta às 15h.", False),
        ("Pode ser 10/12?", False),
        ("Tenho às 18:00 ou 19:30", False),
        ("Em 2 horas te respondo", True),
        # Duração não é horário.
        ("A aula experimental é 1h com um professor. Tenho terça 08/12 às 18h00, pode ser?", True),
        ("Cada aula tem 1h30 de duração.", True),
        ("São 2h por semana, ao vivo.", True),
        ("Aula de 1h, às 15h.", False),
        ("Pode ser terça 15h com o professor Tex?", False),
    ],
)
def test_horario_so_da_lista_quando_fala_de_agenda(reply, ok):
    assert (guard_output(reply, None, ctx(about_schedule=True)) == []) is ok


def test_horario_nao_e_checado_fora_da_agenda():
    assert guard_output("Abrimos às 9h.", None, ctx(about_schedule=False)) == []


@pytest.mark.parametrize(
    "reply, ok",
    [
        ("Vou mandar para ana@x.com", True),
        ("Fale com contato@hidehigh.com.br", True),
        ("Escreva para joao@outro.com", False),
        ("Seu CPF 529.982.247-25 está ok", True),
        ("O CPF 111.444.777-35 é do titular", False),
        ("Te ligo no (11) 98765-4321", True),
        ("Nosso fixo é (21) 3333-4444", True),
        ("Ligue para (31) 99999-1234", False),
    ],
)
def test_dado_pessoal_so_do_lead_ou_da_empresa(reply, ok):
    assert (guard_output(reply, None, ctx()) == []) is ok


def test_nao_repete_resposta_enviada():
    sent = {reply_hash("Qual é o seu e-mail?")}
    assert guard_output("qual é o seu E-MAIL", None, ctx(sent_hashes=sent)) == [
        "repetiu uma resposta já enviada nesta conversa"
    ]


def test_ate_mil_caracteres():
    assert guard_output("a" * 1001, None, ctx()) == ["passou de 1000 caracteres"]
    assert guard_output("a" * 1000, None, ctx()) == []


# render_template --------------------------------------------------------------------------


def tcfg(reply_mode="template_when_possible"):
    return make_cfg(
        [
            intent(
                "coleta",
                [
                    field(
                        "email",
                        "email",
                        label="E-mail",
                        ask_templates=["Qual é o seu {label}?", "Me passa o e-mail?"],
                    ),
                    field(
                        "plano",
                        "option",
                        label="Plano",
                        validation={"options": ["Básico", "Anual"]},
                        ask_templates=["{label}? Pode ser {opcoes}."],
                    ),
                ],
                is_default=True,
                reply_mode=reply_mode,
            ),
            agendamento(reply_mode=reply_mode),
        ]
    )


def render(cfg, state, plan, **kw):
    kw.setdefault("slots", SLOTS)
    kw.setdefault("acknowledged", False)
    kw.setdefault("asked_question", False)
    kw.setdefault("first_reply", False)
    return render_template(cfg, state, plan, **kw)


def test_modelo_de_pedido_de_campo():
    cfg = tcfg()
    out = render(cfg, fresh(cfg, replies=1), _plan("ask_field", intent="coleta", field="email"))
    assert out == {"text": "Qual é o seu E-mail?", "template_key": "coleta.email.ask.0"}


def test_modelo_com_agradecimento_quando_validou_algo():
    cfg = tcfg()
    out = render(
        cfg,
        fresh(cfg, replies=1, turn_count=2),
        _plan("ask_field", intent="coleta", field="email"),
        acknowledged=True,
    )
    assert out["text"] == "Obrigado! Qual é o seu E-mail?"


def test_modelo_preenche_opcoes():
    cfg = tcfg()
    out = render(cfg, fresh(cfg, replies=1), _plan("ask_field", intent="coleta", field="plano"))
    assert out["text"] == "Plano? Pode ser Básico ou Anual."


def test_modelo_de_horario_usa_os_horarios_do_turno():
    cfg = tcfg()
    out = render(cfg, fresh(cfg, replies=1), _plan("ask_field", intent="agendamento", field="horario"))
    assert "terça-feira 08/12 às 18h00 ou quarta-feira 09/12 às 10h00" in out["text"]


def test_modelo_de_invalido_preenche_erro():
    cfg = tcfg()
    out = render(
        cfg, fresh(cfg, replies=1), _plan("reask_invalid", intent="coleta", field="email", error="faltou o @")
    )
    assert out["text"] == "Não deu certo (faltou o @). Pode conferir?"


def test_modelo_ja_enviado_passa_para_a_proxima_variacao_e_esgota():
    cfg = tcfg()
    s = fresh(cfg, replies=3)
    plan = _plan("ask_field", intent="coleta", field="email")
    remember_reply(s, "Qual é o seu E-mail?")
    assert render(cfg, s, plan)["template_key"] == "coleta.email.ask.1"
    remember_reply(s, "Me passa o e-mail?")
    assert render(cfg, s, plan) is None


@pytest.mark.parametrize(
    "kw",
    [{"first_reply": True}, {"asked_question": True}],
)
def test_sem_modelo_na_primeira_resposta_ou_com_pergunta(kw):
    cfg = tcfg()
    assert (
        render(cfg, fresh(cfg, replies=1), _plan("ask_field", intent="coleta", field="email"), **kw) is None
    )


def test_sem_modelo_em_always_generate():
    cfg = tcfg("always_generate")
    assert render(cfg, fresh(cfg, replies=1), _plan("ask_field", intent="coleta", field="email")) is None


@pytest.mark.parametrize("kind", ["converse", "answer_and_resume", "greet", "farewell"])
def test_planos_que_sempre_geram(kind):
    cfg = tcfg()
    assert render(cfg, fresh(cfg, replies=1), _plan(kind, intent="coleta", field="email")) is None


def test_explicar_recusa_sempre_gera():
    cfg = tcfg()
    assert (
        render(cfg, fresh(cfg, replies=1), _plan("ask_field", intent="coleta", field="email", explain=True))
        is None
    )


def test_confirmacao_de_agendamento():
    cfg = tcfg()
    s = fresh(cfg, replies=2, booked_at=SLOTS[0]["start"])
    out = render(cfg, s, _plan("confirm_completion", intent="agendamento", notes=["booked"]))
    assert out["text"] == "Pronto! Ficou marcado para terça-feira 08/12 às 18h00. Até lá!"


def test_aviso_de_transferencia_e_limite_sem_resposta():
    cfg = tcfg()
    assert render(cfg, fresh(cfg, replies=2), _plan("handoff", intent="coleta", reason="requested"))["text"]
    assert (
        render(cfg, fresh(cfg, replies=2), _plan("handoff", intent="coleta", reason="limit:tokens")) is None
    )


# Estado -----------------------------------------------------------------------------------


def test_reidratacao_a_partir_do_contexto():
    cfg = make_cfg()
    state = rehydrate(
        cfg,
        {
            "lead": {
                "fields": [{"label": "Nome", "value": "Ana"}, {"label": "C.P.F.", "value": "529.982.247-25"}]
            },
            "contact": {"email": "ana@x.com"},
            "booked_at": SLOTS[0]["start"],
        },
        [
            {"role": "assistant", "text": "Oi!"},
            {"role": "user", "text": "oi"},
            {"role": "assistant", "text": "Tudo?"},
        ],
    )
    assert state["rehydrated"] is True
    q = state["fields"]["qualificacao"]
    assert q["nome"] == {**q["nome"], "status": VALID, "value": "Ana"}
    assert q["cpf"]["status"] == VALID
    assert state["fields"]["agendamento"]["email"]["value"] == "ana@x.com"
    assert state["fields"]["agendamento"]["horario"]["status"] == VALID
    assert state["completed"] == ["agendamento"]
    assert state["replies"] == 2 and len(state["sent_reply_hashes"]) == 2


def test_mudanca_de_versao_tira_campo_removido_e_poe_novo_pendente():
    old = make_cfg(version=3)
    s = fresh(old)
    s["fields"]["qualificacao"]["nome"]["status"] = VALID
    new = make_cfg(
        [
            qualificacao(fields=[field("nome", "name"), field("site", "url", position=1)], is_default=False),
            conversa(),
        ],
        version=4,
    )
    out = ensure_fields(new, s)
    assert set(out["fields"]["qualificacao"]) == {"nome", "site"}
    assert out["fields"]["qualificacao"]["nome"]["status"] == VALID
    assert out["fields"]["qualificacao"]["site"]["status"] == "pending"
    assert "agendamento" not in out["fields"]
    assert out["config_version"] == 4 and out["config_changes"] == [{"from": 3, "to": 4}]


def test_resumo_nao_tem_valores():
    cfg = make_cfg()
    s = fresh(cfg, intent_stack=["conversa", "qualificacao"])
    s["fields"]["qualificacao"]["nome"].update({"status": VALID, "value": "Ana"})
    s["fields"]["qualificacao"]["cpf"].update({"status": "invalid", "attempts": 1})
    out = summary(cfg, s, "collecting")
    assert out == {
        "intent": "qualificacao",
        "step": "collecting",
        "pending": ["cpf", "empresa"],
        "invalid": ["cpf"],
        "attempts": {"cpf": 1},
        "completed": [],
    }
    assert "Ana" not in repr(out)


def test_visao_publica_esconde_sensivel():
    cfg = make_cfg()
    s = fresh(cfg)
    s["fields"]["qualificacao"]["cpf"].update({"status": VALID, "value": "529.982.247-25"})
    s["fields"]["qualificacao"]["nome"].update({"status": VALID, "value": "Ana"})
    out = public_view(s)
    assert out["fields"]["qualificacao"]["cpf"]["value"] == "***"
    assert out["fields"]["qualificacao"]["nome"]["value"] == "Ana"
    assert "sent_reply_hashes" not in out


def test_textos_auxiliares():
    assert normalize_key("E-mail") == normalize_key("e_mail") == "email"
    assert normalize_key("Endereço Completo") == "enderecocompleto"
    assert join_options(["a"]) == "a" and join_options(["a", "b", "c"]) == "a, b ou c"


def test_estado_vindo_do_php_com_objeto_vazio_como_lista():
    """O simulador guarda o estado no Laravel: `{}` volta como `[]`."""
    from kontaty_ai.engine.decide import apply_turn
    from kontaty_ai.engine.state import empty_state, ensure_fields
    from tests.engine_factory import make_cfg, sig

    cfg = make_cfg()
    state = ensure_fields(cfg, empty_state(cfg))
    state["intent_turns"] = []
    state["fields"]["conversa"] = []
    fixed = ensure_fields(cfg, state)
    assert fixed["intent_turns"] == {} and fixed["fields"]["conversa"] == {}
    apply_turn(cfg, fixed, sig())
