"""Busca do turno: consultas contextualizadas, canais (conhecimento x
orientação), suficiência com busca complementar e o que vai ao modelo.

Genérico: empresas fictícias, nada da HideHigh.
"""

# ruff: noqa: F811
import hashlib

from tests.engine_factory import conversa, make_cfg
from tests.integration.test_agent_turns import body, compose, make_api, understand  # noqa: F401

HISTORY = [
    {"role": "user", "text": "oi"},
    {"role": "assistant", "text": "Oi! Posso te ajudar com o clareamento dental?"},
]


def index(api, ws, agent, mid, title, content, category=None):
    r = api.call(
        "POST",
        "/v1/knowledge/materials",
        {
            "workspace_id": ws,
            "agent_id": agent,
            "material_id": mid,
            "version": 1,
            "content_hash": hashlib.sha256(content.encode()).hexdigest(),
            "title": title,
            "category": category,
            "content": content,
        },
    )
    assert r.status_code == 200, r.text


def setup(make_api, new_ids):
    ws, agent, *mids = new_ids(5)
    cfg = make_cfg([conversa()], workspace_id=ws, agent_id=agent)
    return make_api(cfg), cfg, ws, agent, mids


def turn(api, cfg, text, u, knowledge=None, history=HISTORY):
    api.gemini.queue += [u, compose("Te explico!")]
    r = api.turn(
        body(
            text,
            cfg=cfg,
            thread=f"ws{cfg.workspace_id}:a{cfg.agent_id}:c123",
            history=history,
            knowledge=knowledge or {"min_score": 0.3, "rel_delta": 0.3},
        )
    )
    return r, api.gemini.bodies[-1]["systemInstruction"]["parts"][0]["text"]


def test_consultas_original_contextualizada_e_alternativas_num_lote(make_api, new_ids):
    api, cfg, ws, agent, (m1, m2, m3) = setup(make_api, new_ids)
    index(
        api, ws, agent, m1, "Clareamento dental", "Clareamento dental feito em duas sessões no consultório."
    )
    index(
        api,
        ws,
        agent,
        m2,
        "Como a clínica trabalha",
        "A clínica trabalha com avaliação, plano de tratamento e retorno.",
    )
    before = len(api.embeddings.requests)
    r, _ = turn(
        api,
        cfg,
        "como funciona?",
        understand(
            asked_question=True,
            needs_material=True,
            search_query="como funciona o clareamento dental",
            search_alternatives=["como a clínica trabalha"],
        ),
        knowledge={"min_score": 0.3, "rel_delta": 1.0},
    )
    ctx = r["context"]
    assert ctx["queries"] == {
        "original": "como funciona?",
        "contextualizada": "como funciona o clareamento dental",
        "alternativa_1": "como a clínica trabalha",
    }
    # As três consultas saem num só pedido de embeddings.
    query_batches = [
        b
        for b in api.embeddings.bodies[before:]
        if b["requests"][0]["content"]["parts"][0]["text"].startswith("task:")
    ]
    assert len(query_batches) == 1 and len(query_batches[0]["requests"]) == 3
    sent = {s["material_id"] for s in ctx["sent"] if "material_id" in s}
    assert sent == {m1, m2}, "cada leitura da pergunta trouxe o seu material"
    assert {d["query"] for d in ctx["documents"] if d["included"]} == {"contextualizada", "alternativa_1"}
    assert ctx["sufficiency"] == "suficiente" and r["llm_calls"] == 2


def test_treinamento_e_orientacao_e_fato_e_conhecimento(make_api, new_ids):
    api, cfg, ws, agent, (fact, train, _) = setup(make_api, new_ids)
    index(
        api,
        ws,
        agent,
        fact,
        "Clareamento dental",
        "O clareamento dental é feito em duas sessões no consultório.",
    )
    index(
        api,
        ws,
        agent,
        train,
        "quanto custa o clareamento",
        "Quando o cliente disser algo como:\n«quanto custa o clareamento dental»\n\n"
        "Orientação da equipe: diga que o valor sai na avaliação gratuita.",
        category="Treinamento",
    )
    r, system = turn(
        api,
        cfg,
        "quanto custa o clareamento dental?",
        understand(
            asked_question=True, needs_material=True, search_query="quanto custa o clareamento dental"
        ),
    )
    channels = {d["material_id"]: (d["channel"], d["included"]) for d in r["context"]["documents"]}
    assert channels[train] == ("orientacao", True) and channels[fact] == ("conhecimento", True)

    # Orientação da equipe é instrução autorizada (fora de <dados>); fato vai como conhecimento.
    guidance = system.index("ORIENTAÇÕES DA EQUIPE PARA ESTE ASSUNTO")
    knowledge = system.index("<conhecimento>")
    assert "diga que o valor sai na avaliação gratuita" in system[guidance:knowledge]
    assert "duas sessões no consultório" in system[knowledge:]
    assert '<dados tipo="materiais">' not in system
    # A conversa (texto do cliente) continua como dado não confiável.
    user = api.gemini.bodies[-1]["contents"][-1]["parts"][0]["text"]
    assert '<dados tipo="conversa">' in user and "quanto custa o clareamento dental?" in user
    assert r["context"]["sufficiency"] == "suficiente"


def test_so_orientacao_sem_fato_dispara_a_busca_complementar(make_api, new_ids):
    api, cfg, ws, agent, (fact, train, _) = setup(make_api, new_ids)
    index(
        api,
        ws,
        agent,
        fact,
        "Clareamento dental",
        "Clareamento dental: duas sessões no consultório, com moldeira.",
    )
    index(
        api,
        ws,
        agent,
        train,
        "e como funciona",
        "Quando o cliente disser algo como:\n«e como funciona?»\n\nOrientação da equipe: explique em duas frases.",
        category="Treinamento",
    )
    r, system = turn(
        api,
        cfg,
        "e como funciona?",
        understand(asked_question=True, needs_material=True, search_query="e como funciona?"),
        knowledge={"min_score": 0.2, "rel_delta": 0.05},
    )
    ctx = r["context"]
    assert [a["pass"] for a in ctx["attempts"]] == ["principal", "complementar"]
    assert "Posso te ajudar com o clareamento dental?" in ctx["queries"]["complementar"]
    assert ctx["sufficiency"] == "complementada"
    assert "duas sessões no consultório" in system and "explique em duas frases" in system
    assert r["llm_calls"] == 2, "a busca complementar não chama o modelo de linguagem"


def test_nada_sobre_o_assunto_a_resposta_nao_inventa(make_api, new_ids):
    api, cfg, ws, agent, (fact, _, _) = setup(make_api, new_ids)
    index(api, ws, agent, fact, "Clareamento dental", "Clareamento dental: duas sessões no consultório.")
    r, system = turn(
        api,
        cfg,
        "vocês aceitam criptomoeda?",
        understand(asked_question=True, needs_material=True, search_query="aceitam pagamento em criptomoeda"),
        knowledge={"min_score": 0.6, "rel_delta": 0.05},
        history=[],
    )
    assert r["context"]["sufficiency"] == "insuficiente" and r["retrieval"] == []
    assert "não trazem a informação pedida" in system and "<conhecimento>" not in system


def test_sem_pergunta_nao_busca_nem_marca_suficiencia(make_api, new_ids):
    api, cfg, *_ = setup(make_api, new_ids)
    api.gemini.queue += [understand(), compose("Legal!")]
    r = api.turn(body("legal", cfg=cfg, thread=f"ws{cfg.workspace_id}:a{cfg.agent_id}:c123"))
    assert r["context"]["strategy"] == "none" and "sufficiency" not in r["context"]
    assert api.embeddings.bodies == []


def test_understand_recebe_o_momento_da_conversa(make_api):
    from tests.engine_factory import SLOTS

    api = make_api()
    api.gemini.queue += [
        understand(intent_key="agendamento", scheduling_interest=True),
        compose("Tenho terça-feira 08/12 às 18h00. Pode ser?"),
        understand(asked_question=True, needs_material=True, search_query="como funciona a aula"),
        compose("Te explico!"),
    ]
    first = api.turn(body("quero marcar", context={"slots": SLOTS}))
    api.accept(first["turn_id"], first["checkpoint_id"])
    api.turn(
        body(
            "antes de marcar, como funciona?",
            context={"slots": SLOTS},
            history=[
                {"role": "user", "text": "quero marcar"},
                {"role": "assistant", "text": first["reply"]["text"]},
            ],
        )
    )
    user = api.gemini.bodies[2]["contents"][0]["parts"][0]["text"]
    assert "MOMENTO DA CONVERSA: em andamento: Agendamento; o atendente pediu: Horário" in user


def test_duvida_antes_de_marcar_nao_oferece_horario_nem_pede_dado(make_api, new_ids):
    """O plano não pode anular o treinamento: responde só a dúvida, sem agenda no prompt."""
    from tests.engine_factory import SLOTS, agendamento

    ws, agent, fact = new_ids(3)
    cfg = make_cfg([agendamento(), conversa()], workspace_id=ws, agent_id=agent)
    api = make_api(cfg)
    index(
        api,
        ws,
        agent,
        fact,
        "Como funciona",
        "O atendimento é feito em duas sessões no consultório, com retorno.",
    )
    thread = f"ws{ws}:a{agent}:c123"
    api.gemini.queue += [
        understand(intent_key="agendamento", scheduling_interest=True),
        compose("Tenho terça-feira 08/12 às 18h00. Pode ser?"),
        understand(
            intent_key="agendamento",
            asked_question=True,
            defer_step=True,
            needs_material=True,
            search_query="como funciona o atendimento",
        ),
        compose("São duas sessões no consultório, com retorno. O que mais quer saber?"),
    ]
    first = api.turn(body("quero marcar", cfg=cfg, thread=thread, context={"slots": SLOTS}))
    api.accept(first["turn_id"], first["checkpoint_id"])
    r = api.turn(
        body(
            "antes disso, como funciona?",
            cfg=cfg,
            thread=thread,
            context={"slots": SLOTS},
            history=[
                {"role": "user", "text": "quero marcar"},
                {"role": "assistant", "text": first["reply"]["text"]},
            ],
            knowledge={"min_score": 0.2, "rel_delta": 1.0},
        )
    )
    assert r["plan"] == "converse" and r["state"]["pending"] == ["horario", "email"]
    system = api.gemini.bodies[-1]["systemInstruction"]["parts"][0]["text"]
    assert "duas sessões no consultório" in system
    assert "HORÁRIOS LIVRES" not in system and "DADOS DESTA ETAPA" not in system
    assert "nem ofereça horários" in system and "não peça" in system
    assert r["context"]["moments"] == ["duvida"]
