"""Contexto sob demanda: o que de fato vai ao modelo em cada momento da conversa.

Três empresas fictícias de ramos diferentes, cada uma com o roteiro já
classificado em blocos. Cada teste roda um turno de ponta a ponta e confere o
`systemInstruction` enviado ao Gemini (falso): o que precisa estar e o que não
pode estar. Nada aqui é específico de uma empresa: os mesmos cenários rodam
nas três.
"""

# ruff: noqa: F811
import hashlib

import pytest

from tests.engine_factory import SLOTS, agendamento, conversa, field, make_cfg, qualificacao
from tests.integration.test_agent_turns import body, compose, make_api, understand  # noqa: F401

KNOWLEDGE = {"min_score": 0.3, "rel_delta": 0.25}


def block(id_, kind, text, when=(), heading=None, source="persona"):
    return {"id": id_, "source": source, "kind": kind, "when": list(when), "text": text, "heading": heading}


def company(name, who, rule, opening, conduct, schedule, handoff, farewell, topics, scheduling=True):
    """`topics`: {chave: (texto da orientação, pergunta do cliente)}."""
    blocks = [
        block("p1", "identidade", f"Você é {who}, da {name}."),
        block("p2", "tom", "Fale de forma leve e direta.", heading="## JEITO DE FALAR"),
        block("p3", "regra", rule, heading="## REGRAS"),
        block("p4", "orientacao", opening, ["abertura"], "## ROTEIRO"),
        block("p5", "orientacao", conduct, ["conducao"], "## ROTEIRO"),
        block("p6", "orientacao", schedule, ["agendamento"], "## ROTEIRO"),
        block("p7", "orientacao", handoff, ["transferencia"], "## ROTEIRO"),
        block("p8", "orientacao", farewell, ["encerramento"], "## ROTEIRO"),
    ]
    for i, (text, _question) in enumerate(topics.values(), start=9):
        blocks.append(block(f"p{i}", "orientacao", text, ["duvida"], "## SITUAÇÕES"))
    blocks.append(block("e1", "identidade", f"- Empresa: {name}.", source="company"))
    return {
        "name": name,
        "blocks": blocks,
        "scheduling": scheduling,
        "always": [f"da {name}", "Fale de forma leve e direta.", rule],
        "opening": opening,
        "conduct": conduct,
        "schedule": schedule,
        "handoff": handoff,
        "farewell": farewell,
        "topics": topics,
    }


COMPANIES = {
    "clinica": company(
        "Clínica Sorriso",
        "a Bia",
        "Nunca dê diagnóstico nem indique remédio.",
        "Ao abrir, pergunte se a pessoa já é paciente.",
        "Descubra qual tratamento interessa antes de convidar para a avaliação.",
        "Ao marcar, avise para chegar dez minutos antes.",
        "Ao passar para a recepção, diga que a Carla continua.",
        "Ao encerrar, lembre de trazer documento com foto.",
        {
            "clareamento": (
                "Clareamento dental: o valor depende da avaliação, nunca passe preço fechado de clareamento.",
                "quanto custa o clareamento dental?",
            ),
            "convenio": (
                "Convênio odontológico: aceitamos somente o convênio OdontoPlus.",
                "vocês aceitam convênio odontológico?",
            ),
        },
    ),
    "loja": company(
        "Loja Trama",
        "o Leo",
        "Nunca prometa prazo de entrega sem o CEP.",
        "Ao abrir, pergunte se a pessoa procura peça para ela ou para presente.",
        "Descubra o tamanho e a ocasião antes de sugerir peças.",
        "Ao marcar, combine a retirada no balcão.",
        "Ao passar para o time, diga que o estoque responde.",
        "Ao encerrar, ofereça o cupom VOLTE10.",
        {
            "troca": (
                "Troca de peça: a troca pode ser feita em até trinta dias, com etiqueta.",
                "como funciona a troca de peça?",
            ),
            "frete": (
                "Frete grátis: o frete é grátis acima de trezentos reais.",
                "o frete é grátis?",
            ),
        },
        scheduling=False,
    ),
    "contabil": company(
        "Conta Certa",
        "a Rita",
        "Nunca dê parecer sobre imposto sem o contador revisar.",
        "Ao abrir, pergunte se a empresa já está aberta.",
        "Descubra o regime tributário e o faturamento antes de falar de pacote.",
        "Ao marcar, diga que a reunião é por vídeo.",
        "Ao passar para o contador, diga que o Paulo assume.",
        "Ao encerrar, peça o contrato social.",
        {
            "mei": (
                "Abertura de MEI: a abertura de MEI sai em dois dias úteis.",
                "quanto tempo leva a abertura de MEI?",
            ),
            "honorario": (
                "Honorário mensal: o honorário mensal começa em um salário mínimo.",
                "qual o honorário mensal?",
            ),
        },
    ),
}


def cfg_for(key, ids, **extra):
    c = COMPANIES[key]
    ws, agent = ids
    intents = [conversa()]
    if c["scheduling"]:
        intents = [agendamento(), conversa()]
    return make_cfg(
        extra.pop("intents", intents),
        workspace_id=ws,
        agent_id=agent,
        persona="ROTEIRO INTEIRO QUE NÃO DEVE IR QUANDO HÁ BLOCOS",
        company_summary="PERFIL INTEIRO QUE NÃO DEVE IR QUANDO HÁ BLOCOS",
        context_blocks=extra.pop("context_blocks", c["blocks"]),
        capabilities={
            "qualification": {"enabled": True, "criteria": ""},
            "scheduling": {"enabled": c["scheduling"], "invite_email": True, "calendar": "default"},
        },
        **extra,
    )


def run(api, cfg, text, *responses, **extra):
    api.gemini.queue += list(responses)
    extra.setdefault("knowledge", KNOWLEDGE)
    r = api.turn(body(text, cfg=cfg, thread=f"ws{cfg.workspace_id}:a{cfg.agent_id}:c123", **extra))
    return r, api.gemini.bodies[-1]["systemInstruction"]["parts"][0]["text"]


def assert_payload(c, system, present=(), absent=()):
    for text in c["always"]:
        assert text in system, f"fixo faltando: {text}"
    assert "ROTEIRO INTEIRO" not in system and "PERFIL INTEIRO" not in system
    for text in present:
        assert text in system, f"faltou: {text}"
    for text in absent:
        assert text not in system, f"sobrou: {text}"


def topic_texts(c):
    return [text for text, _ in c["topics"].values()]


@pytest.mark.parametrize("key", list(COMPANIES))
def test_saudacao_leva_abertura_e_conducao_sem_busca(make_api, new_ids, key):
    c, cfg = COMPANIES[key], cfg_for(key, new_ids(2))
    api = make_api(cfg)
    r, system = run(api, cfg, "Oi, boa tarde!", compose("Oi! Tudo bem?"), context={"slots": SLOTS})
    assert r["plan"] == "greet" and r["llm_calls"] == 1
    assert_payload(
        c,
        system,
        present=[c["opening"], c["conduct"]],
        absent=[c["schedule"], c["handoff"], c["farewell"], *topic_texts(c), "HORÁRIOS LIVRES", "MATERIAIS"],
    )
    assert api.embeddings.bodies == []
    assert r["context"]["strategy"] == "none" and r["context"]["moments"] == ["abertura", "conducao"]


@pytest.mark.parametrize("key", list(COMPANIES))
@pytest.mark.parametrize("topic", [0, 1])
def test_pergunta_leva_so_a_orientacao_do_assunto(make_api, new_ids, key, topic):
    c, cfg = COMPANIES[key], cfg_for(key, new_ids(2))
    api = make_api(cfg)
    wanted, question = list(c["topics"].values())[topic]
    other = list(c["topics"].values())[1 - topic][0]
    r, system = run(
        api,
        cfg,
        question,
        understand(asked_question=True, needs_material=True, search_query=question),
        compose("Vou te explicar."),
        history=[{"role": "user", "text": "oi"}, {"role": "assistant", "text": "Oi! Como posso ajudar?"}],
    )
    assert r["plan"] == "converse" and r["llm_calls"] == 2
    assert_payload(
        c,
        system,
        present=[wanted, c["conduct"]],
        absent=[other, c["opening"], c["schedule"], c["handoff"], c["farewell"]],
    )
    report = r["context"]
    assert report["strategy"] != "none" and "duvida" in report["moments"]
    included = [g for g in report["guidance"] if g["included"]]
    assert len(included) == 1 and included[0]["score"] >= KNOWLEDGE["min_score"]
    assert any(not g["included"] and g["reason"] for g in report["guidance"])


@pytest.mark.parametrize("key", list(COMPANIES))
def test_pergunta_sem_nada_parecido_nao_leva_orientacao_de_assunto(make_api, new_ids, key):
    c, cfg = COMPANIES[key], cfg_for(key, new_ids(2))
    api = make_api(cfg)
    question = "aceitam pagamento em criptomoeda?"
    r, system = run(
        api,
        cfg,
        question,
        understand(asked_question=True, needs_material=True, search_query=question),
        compose("Vou confirmar com a equipe."),
        knowledge={"min_score": 0.6, "rel_delta": 0.05},
    )
    assert_payload(c, system, absent=[*topic_texts(c), "MATERIAIS"])
    assert r["retrieval"] == [] and all(not g["included"] for g in r["context"]["guidance"])


@pytest.mark.parametrize("key", [k for k, c in COMPANIES.items() if c["scheduling"]])
def test_pedido_de_horario_na_primeira_mensagem_leva_so_agendamento(make_api, new_ids, key):
    c, cfg = COMPANIES[key], cfg_for(key, new_ids(2))
    api = make_api(cfg)
    r, system = run(
        api,
        cfg,
        "Olá! Vim pelo site e quero marcar um horário.",
        understand(intent_key="agendamento", scheduling_interest=True),
        compose("Oi! Tenho terça-feira 08/12 às 18h00 ou quarta-feira 09/12 às 10h00. Qual fica melhor?"),
        context={"slots": SLOTS},
    )
    assert r["plan"] == "ask_field"
    assert_payload(
        c,
        system,
        present=[c["schedule"], "HORÁRIOS LIVRES"],
        absent=[c["opening"], c["conduct"], c["handoff"], c["farewell"], *topic_texts(c), "MATERIAIS"],
    )
    assert api.embeddings.bodies == [] and r["context"]["moments"] == ["agendamento"]
    assert r["context"]["intent"] == "agendamento" and r["context"]["strategy"] == "none"


@pytest.mark.parametrize("key", list(COMPANIES))
def test_pedido_de_humano_leva_so_transferencia(make_api, new_ids, key):
    c, cfg = COMPANIES[key], cfg_for(key, new_ids(2))
    api = make_api(cfg)
    r, system = run(
        api,
        cfg,
        "quero falar com uma pessoa",
        understand(wants_human=True),
        compose("Claro, já chamo alguém do time."),
        history=[{"role": "user", "text": "oi"}, {"role": "assistant", "text": "Oi! Como posso ajudar?"}],
    )
    assert r["plan"] == "handoff"
    assert_payload(
        c,
        system,
        present=[c["handoff"]],
        absent=[c["opening"], c["conduct"], c["schedule"], c["farewell"], *topic_texts(c), "HORÁRIOS LIVRES"],
    )
    assert api.embeddings.bodies == [] and r["context"]["moments"] == ["transferencia"]


@pytest.mark.parametrize("key", list(COMPANIES))
def test_coleta_de_dados_leva_conducao(make_api, new_ids, key):
    c = COMPANIES[key]
    cfg = cfg_for(
        key,
        new_ids(2),
        intents=[
            qualificacao([field("nome", "name", label="Nome", maps_to="lead.name")], is_default=True),
            conversa(is_default=False),
        ],
    )
    api = make_api(cfg)
    r, system = run(
        api,
        cfg,
        "tenho interesse",
        understand(intent_key="qualificacao"),
        compose("Legal! Como você se chama?"),
        history=[{"role": "user", "text": "oi"}, {"role": "assistant", "text": "Oi! Como posso ajudar?"}],
    )
    assert r["plan"] == "ask_field"
    assert_payload(
        c,
        system,
        present=[c["conduct"]],
        absent=[c["opening"], c["schedule"], c["handoff"], c["farewell"], *topic_texts(c)],
    )


def test_material_e_orientacao_entram_juntos_sem_repetir(make_api, new_ids):
    c = COMPANIES["clinica"]
    ws, agent, mat, dup = new_ids(4)
    cfg = cfg_for("clinica", (ws, agent))
    api = make_api(cfg)
    fresh = "Tabela do clareamento dental: sessão em consultório ou moldeira para casa."
    repeated = c["topics"]["clareamento"][0]
    for material_id, title, content in ((mat, "Clareamento dental", fresh), (dup, "Clareamento", repeated)):
        r = api.call(
            "POST",
            "/v1/knowledge/materials",
            {
                "workspace_id": ws,
                "agent_id": agent,
                "material_id": material_id,
                "version": 1,
                "content_hash": hashlib.sha256(content.encode()).hexdigest(),
                "title": title,
                "content": content,
            },
        )
        assert r.status_code == 200, r.text
    question = "quanto custa o clareamento dental?"
    r, system = run(
        api,
        cfg,
        question,
        understand(asked_question=True, needs_material=True, search_query=question),
        compose("Depende da avaliação."),
        knowledge={"min_score": 0.2, "rel_delta": 1.0},
    )
    assert_payload(c, system, present=[repeated, "moldeira para casa"], absent=[c["topics"]["convenio"][0]])
    assert system.count("nunca passe preço fechado de clareamento") == 1
    docs = {d["material_id"]: d for d in r["context"]["documents"]}
    assert docs[mat]["included"] is True and docs[mat]["score"] > 0
    # O mesmo texto existe como orientação e como material: entra um só, o outro sai como repetido.
    guidance = next(g for g in r["context"]["guidance"] if g["id"] == "p9")
    assert [docs[dup]["included"], guidance["included"]].count(True) == 1
    loser = guidance if docs[dup]["included"] else docs[dup]
    assert loser["reason"] == "repetido"


def test_agente_sem_classificacao_manda_o_roteiro_inteiro(make_api, new_ids):
    """Sem blocos (classificação ainda não rodou), nenhuma instrução do cliente some."""
    ws, agent = new_ids(2)
    cfg = make_cfg(
        [conversa()],
        workspace_id=ws,
        agent_id=agent,
        persona="Você é a Bia. REGRA DO CLIENTE: nunca dê diagnóstico.",
        company_summary="- Empresa: Clínica Sorriso.",
    )
    api = make_api(cfg)
    r, system = run(api, cfg, "estou pensando em começar", understand(), compose("Legal! Me conta mais."))
    assert "REGRA DO CLIENTE: nunca dê diagnóstico." in system and "Clínica Sorriso" in system
    assert r["context"]["classified"] is False


def test_relatorio_do_contexto_diz_a_origem_de_cada_bloco(make_api, new_ids):
    cfg = cfg_for("clinica", new_ids(2))
    api = make_api(cfg)
    r, system = run(
        api,
        cfg,
        "quero marcar",
        understand(intent_key="agendamento", scheduling_interest=True),
        compose("Tenho terça-feira 08/12 às 18h00. Pode ser?"),
        context={"slots": SLOTS},
    )
    report = r["context"]
    blocks = {b["name"]: b for b in report["blocks"]}
    assert blocks["persona"]["source"] == "roteiro do agente (fixo)"
    assert blocks["guidance"]["source"] == "roteiro do agente (momento)"
    assert blocks["slots"]["source"] == "agenda" and blocks["history"]["source"] == "histórico"
    assert all(b["chars"] > 0 for b in report["blocks"])
    assert report["classified"] is True and report["guidance_ids"] == ["p6"]
    assert report["plan"] == "ask_field" and report["intent"] == "agendamento"
    assert set(report["tokens_by_step"]) == {"agent_understand", "agent_compose"}
    assert report["tokens_total"] == sum(report["tokens_by_step"].values())
    assert report["prompt_chars"] >= len(system)


def test_historico_longo_entra_so_o_recente(make_api, new_ids):
    cfg = cfg_for("loja", new_ids(2))
    api = make_api(cfg)
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "text": f"fala antiga número {i}"} for i in range(30)
    ]
    api.gemini.queue += [understand(), compose("Entendi!")]
    r = api.turn(body("certo", cfg=cfg, thread=f"ws{cfg.workspace_id}:a{cfg.agent_id}:c123", history=history))
    user = api.gemini.bodies[-1]["contents"][-1]["parts"][0]["text"]
    assert "fala antiga número 29" in user and "fala antiga número 5" not in user
    assert r["context"]["history_left_out"] > 0
