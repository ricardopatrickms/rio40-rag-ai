"""Seleção do que entra no prompt: nota mínima, margem, repetição, tetos e histórico."""

from kontaty_ai.engine import context as ctx

LIMITS = {"min_score": 0.66, "rel_delta": 0.05, "candidates": 8, "max_items": 5, "max_chars": 2400}
CHANNELS = {**LIMITS, "max_items": 4, "max_chars": 2000, "guidance_max_items": 2, "guidance_max_chars": 1000}


def cand(ref, score, text=None, kind="material"):
    return {
        "kind": kind,
        "ref": ref,
        "score": score,
        "text": text or f"conteúdo exclusivo do item {ref} " * 3,
    }


def test_policy_padroes_e_limites_do_laravel():
    assert ctx.policy({}) == {
        "min_score": ctx.MIN_SCORE,
        "rel_delta": ctx.REL_DELTA,
        "candidates": ctx.CANDIDATES_K,
        "max_items": ctx.POOL_MAX_ITEMS,
        "max_chars": ctx.POOL_MAX_CHARS,
        "guidance_max_items": ctx.GUIDANCE_MAX_ITEMS,
        "guidance_max_chars": ctx.GUIDANCE_MAX_CHARS,
    }
    # 0 ou lixo não desliga a nota mínima; valores absurdos são limitados.
    p = ctx.policy({"min_score": 0, "rel_delta": "x", "candidates": 999, "max_items": None, "max_chars": 1})
    assert p["min_score"] == ctx.MIN_SCORE and p["rel_delta"] == ctx.REL_DELTA
    assert p["candidates"] == 20 and p["max_items"] == ctx.POOL_MAX_ITEMS and p["max_chars"] == 200
    assert ctx.policy({"min_score": 0.8, "max_items": 2})["min_score"] == 0.8


def test_nada_passa_da_nota_minima_e_nada_entra():
    included, discarded = ctx.select_pool([cand("a", 0.61), cand("b", 0.50)], [], LIMITS)
    assert included == []
    assert {d["reason"] for d in discarded} == {"abaixo_da_nota_minima"}


def test_margem_em_relacao_ao_melhor():
    included, discarded = ctx.select_pool([cand("a", 0.80), cand("b", 0.76), cand("c", 0.70)], [], LIMITS)
    assert [c["ref"] for c in included] == ["a", "b"]
    assert [(d["ref"], d["reason"]) for d in discarded] == [("c", "longe_do_melhor")]


def test_material_e_orientacao_disputam_o_mesmo_espaco():
    pool = [cand("m1", 0.70), cand("p9", 0.74, kind="guidance"), cand("m2", 0.71)]
    included, _ = ctx.select_pool(pool, [], {**LIMITS, "max_items": 2})
    assert [(c["kind"], c["ref"]) for c in included] == [("guidance", "p9"), ("material", "m2")]


def test_repetido_com_o_que_ja_esta_no_prompt_ou_com_outro_item():
    fixed = ["A aula experimental é gratuita e dura uma hora com um professor da escola."]
    pool = [
        cand("a", 0.80, "Aula experimental gratuita: dura uma hora, com professor da escola."),
        cand("b", 0.79, "O plano mensal custa trezentos reais e inclui quatro aulas por semana."),
        cand("c", 0.78, "Plano mensal: custa trezentos reais, inclui quatro aulas por semana."),
    ]
    included, discarded = ctx.select_pool(pool, fixed, LIMITS)
    assert [c["ref"] for c in included] == ["b"]
    assert {d["ref"]: d["reason"] for d in discarded} == {"a": "repetido", "c": "repetido"}


def test_texto_curto_nunca_conta_como_repetido():
    assert ctx.is_duplicate("sim, pode", [{"sim", "pode"}]) is False


def test_tetos_de_itens_e_de_tamanho():
    pool = [cand(str(i), 0.80 - i / 1000) for i in range(8)]
    included, discarded = ctx.select_pool(pool, [], LIMITS)
    assert len(included) == 5 and {d["reason"] for d in discarded} == {"limite_de_itens"}

    big = [cand("a", 0.80, "x" * 1500), cand("b", 0.79, "y" * 1500), cand("c", 0.78, "z" * 500)]
    included, discarded = ctx.select_pool(big, [], LIMITS)
    assert [c["ref"] for c in included] == ["a", "c"]
    assert [(d["ref"], d["reason"]) for d in discarded] == [("b", "limite_de_tamanho")]


def test_primeiro_item_maior_que_o_teto_entra_cortado():
    included, _ = ctx.select_pool([cand("a", 0.9, "x" * 5000)], [], LIMITS)
    assert len(included[0]["text"]) == 2400 and included[0]["truncated"] is True


def test_cosine():
    assert ctx.cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert ctx.cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert ctx.cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_historico_curto_entra_inteiro():
    history = [{"role": "user", "text": "oi"}, {"role": "assistant", "text": "Oi! Como posso ajudar?"}]
    items, left = ctx.select_history(history, ["quero saber o preço"])
    assert items == [
        ("cliente", "oi"),
        ("atendente", "Oi! Como posso ajudar?"),
        ("cliente (nova)", "quero saber o preço"),
    ]
    assert left == 0


def test_historico_longo_fica_com_as_mais_novas():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"mensagem {i}"} for i in range(30)]
    items, left = ctx.select_history(history, ["nova"])
    assert len(items) == ctx.HISTORY_MAX_MESSAGES and left == 30 - (ctx.HISTORY_MAX_MESSAGES - 1)
    assert items[-1] == ("cliente (nova)", "nova") and items[-2][1] == "mensagem 29"
    assert items[0][1] == "mensagem 23"


def test_historico_respeita_o_teto_de_caracteres_mas_mantem_a_ultima_fala():
    history = [
        {"role": "user", "text": "a" * 900},
        {"role": "assistant", "text": "b" * 900},
        {"role": "assistant", "text": "c" * 3000},
    ]
    items, left = ctx.select_history(history, ["sim"])
    assert [who for who, _ in items] == ["atendente", "cliente (nova)"]
    assert items[0][1] == "c" * 3000 and left == 2


def chunk(mid, score, text, category="Base", cid=0):
    return {"material_id": mid, "chunk_id": cid, "score": score, "text": text, "category": category}


def mat(mid, score, text, category="Base"):
    c = chunk(mid, score, text, category)
    return {"kind": "material", "ref": f"{mid}:0", "score": score, "text": text, "chunk": c}


def test_canal_pela_origem_nunca_pelo_texto():
    assert ctx.channel(mat(1, 0.8, "Faça sempre assim.", "Treinamento")) == ctx.GUIDANCE
    assert ctx.channel(mat(2, 0.8, "Faça sempre assim.", "Situações")) == ctx.KNOWLEDGE
    assert ctx.channel({"kind": "guidance", "ref": "p3", "score": 0.8, "text": "x"}) == ctx.GUIDANCE


def test_exemplo_de_conduta_parecido_nao_tira_o_fato_do_prompt():
    """O treinamento tem nota maior, mas cada canal tem o seu corte: o fato entra."""
    pool = [
        mat(31, 0.83, "Quando o cliente pedir para marcar, ofereça dois horários da agenda.", "Treinamento"),
        mat(2, 0.74, "O curso tem aulas ao vivo com professor e um plano individual por aluno."),
        mat(9, 0.60, "A loja fica aberta de segunda a sábado, com estacionamento próprio."),
    ]
    included, discarded = ctx.select_channels(pool, [], CHANNELS)
    assert {(c["chunk"]["material_id"], c["channel"]) for c in included} == {
        (31, ctx.GUIDANCE),
        (2, ctx.KNOWLEDGE),
    }
    # Num pool único, o fato teria ficado de fora por estar longe do melhor.
    single, _ = ctx.select_pool(pool, [], LIMITS)
    assert [c["chunk"]["material_id"] for c in single] == [31]
    assert {d["chunk"]["material_id"]: d["reason"] for d in discarded} == {9: "abaixo_da_nota_minima"}


def test_orientacao_nao_repete_o_que_o_conhecimento_ja_trouxe():
    same = "A aula experimental é gratuita, dura uma hora e acontece pelo Google Meet."
    pool = [mat(1, 0.8, same), mat(2, 0.79, same + " ", "Treinamento")]
    included, discarded = ctx.select_channels(pool, [], CHANNELS)
    assert [c["chunk"]["material_id"] for c in included] == [1]
    assert discarded[0]["reason"] == "repetido" and discarded[0]["channel"] == ctx.GUIDANCE


def test_canal_de_orientacao_desligado_pelo_laravel():
    pool = [mat(1, 0.8, "Ofereça dois horários e pergunte qual serve.", "Treinamento")]
    included, discarded = ctx.select_channels(pool, [], {**CHANNELS, "guidance_max_items": 0})
    assert included == [] and discarded[0]["reason"] == "canal_desligado"


def test_margem_maior_na_busca_complementar():
    pool = [
        mat(1, 0.80, "fato um sobre o produto da empresa"),
        mat(2, 0.72, "fato dois sobre o produto vendido"),
    ]
    normal, _ = ctx.select_channels(pool, [], CHANNELS)
    wide, _ = ctx.select_channels(pool, [], CHANNELS, delta_factor=2)
    assert len(normal) == 1 and len(wide) == 2


def test_fusao_fica_com_a_maior_nota_e_a_consulta_que_deu():
    fused = ctx.fuse(
        [
            ("original", [chunk(1, 0.70, "a"), chunk(2, 0.75, "b")]),
            ("contextualizada", [chunk(1, 0.82, "a"), chunk(3, 0.71, "c")]),
        ]
    )
    assert [(c["material_id"], c["score"], c["query"]) for c in fused] == [
        (1, 0.82, "contextualizada"),
        (2, 0.75, "original"),
        (3, 0.71, "contextualizada"),
    ]
    assert fused[0]["scores"] == {"original": 0.70, "contextualizada": 0.82}


def test_treinamento_vale_a_nota_das_palavras_do_cliente():
    """O treinamento é indexado pela fala do cliente: compara com a fala, não com a pergunta reescrita."""
    fused = ctx.fuse(
        [
            ("original", [chunk(7, 0.70, "t", "Treinamento"), chunk(8, 0.81, "u", "Treinamento")]),
            ("contextualizada", [chunk(7, 0.83, "t", "Treinamento"), chunk(9, 0.80, "f")]),
        ]
    )
    assert [(c["material_id"], c["score"], c["query"]) for c in fused] == [
        (8, 0.81, "original"),
        (9, 0.80, "contextualizada"),
        (7, 0.70, "original"),
    ]


def test_treinamento_novo_sobre_o_mesmo_assunto_tambem_entra():
    """Treinamento tem corte mais largo: um novo com nota menor que o antigo
    (mesmo assunto, frase diferente) ainda chega ao modelo."""
    pool = [
        mat(29, 0.88, "Quando perguntar como funciona antes de marcar, explique o básico.", "Treinamento"),
        mat(56, 0.74, "Explique que o plano é personalizado e pergunte o objetivo da pessoa.", "Treinamento"),
    ]
    included, _ = ctx.select_channels(pool, [], CHANNELS)
    assert [c["chunk"]["material_id"] for c in included] == [29, 56]
    # O conhecimento continua com o corte apertado.
    facts = [
        mat(1, 0.88, "fato um sobre o produto da empresa"),
        mat(2, 0.74, "fato dois sobre o produto vendido"),
    ]
    assert len(ctx.select_channels(facts, [], CHANNELS)[0]) == 1
