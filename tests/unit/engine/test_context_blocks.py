"""Divisão do roteiro em unidades e escolha por momento (engine/context_blocks.py)."""

import pytest

from kontaty_ai.engine import context_blocks as cb

ROTEIRO = """Você é a Bia, da Clínica Sorriso.

## JEITO DE FALAR
- Mensagens curtas.
- Nunca dê diagnóstico.

## ABERTURA
Cumprimente e pergunte o que a pessoa procura.

SITUAÇÕES COMUNS:
Cliente: quanto custa o clareamento?
Sim: explique que depende da avaliação.
- Convênio: aceitamos o OdontoPlus.
"""


def test_split_units_uma_por_linha_e_titulo_vira_heading():
    units = cb.split_units("persona", ROTEIRO)
    assert [u.id for u in units] == [f"p{i}" for i in range(1, 8)]
    assert units[0].heading is None and units[0].text.startswith("Você é a Bia")
    assert units[1].heading == "## JEITO DE FALAR" and units[2].heading == "## JEITO DE FALAR"
    assert units[3].heading == "## ABERTURA"
    assert units[4].heading == "SITUAÇÕES COMUNS:"
    assert all("JEITO DE FALAR" not in u.text for u in units)


def test_all_units_prefixos_por_origem():
    units = cb.all_units("Linha um.\nLinha dois.", "- Empresa: X.")
    assert [(u.id, u.source) for u in units] == [("p1", "persona"), ("p2", "persona"), ("e1", "company")]


def test_normalize_sem_classificacao_vira_regra_que_vai_sempre():
    units = cb.split_units("persona", "- Regra A.\n- Regra B.")
    blocks = cb.normalize(None, units)
    assert [b["kind"] for b in blocks] == ["regra", "regra"]
    assert cb.always(blocks) == blocks


@pytest.mark.parametrize(
    "label",
    [
        {"id": "p1", "kind": "inventado", "when": ["duvida"]},
        {"id": "p1", "kind": "orientacao", "when": []},
        {"id": "p1", "kind": "orientacao", "when": ["momento_que_nao_existe"]},
    ],
)
def test_normalize_rotulo_invalido_erra_para_o_lado_de_mandar(label):
    blocks = cb.normalize([label], cb.split_units("persona", "- Nunca prometa prazo."))
    assert blocks[0]["kind"] == "regra" and blocks[0]["when"] == []


def test_normalize_nao_reescreve_o_texto_do_cliente():
    units = cb.split_units("persona", ROTEIRO)
    blocks = cb.normalize([{"id": u.id, "kind": "orientacao", "when": ["duvida"]} for u in units], units)
    original = [line.strip() for line in ROTEIRO.split("\n") if line.strip()]
    for b in blocks:
        for line in b["text"].split("\n"):
            assert line in original


def test_exemplo_de_duas_linhas_fica_junto_e_item_de_lista_separado():
    units = cb.split_units("persona", ROTEIRO)
    labels = [{"id": u.id, "kind": "orientacao", "when": ["duvida"]} for u in units[4:]]
    blocks = cb.normalize(labels, units)
    topical = cb.topical(blocks)
    assert (
        topical[0]["text"] == "Cliente: quanto custa o clareamento?\nSim: explique que depende da avaliação."
    )
    assert topical[1]["text"] == "- Convênio: aceitamos o OdontoPlus."


def test_unidades_de_classificacao_diferente_nao_se_juntam():
    units = cb.split_units("persona", "Fale de forma leve.\nPergunte o objetivo da pessoa.")
    blocks = cb.normalize(
        [{"id": "p1", "kind": "tom"}, {"id": "p2", "kind": "orientacao", "when": ["conducao"]}], units
    )
    assert len(blocks) == 2


def test_juncao_respeita_o_teto_de_tamanho():
    a, b = "a" * 400, "b" * 400
    blocks = cb.normalize(None, cb.split_units("persona", f"{a}\n{b}"))
    assert len(blocks) == 2


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        (dict(plan_kind="greet", first_reply=True), ["abertura", "conducao"]),
        (dict(plan_kind="converse", first_reply=True), ["abertura", "conducao"]),
        # Primeira resposta a uma pergunta ou a um pedido de horário: segue o pedido.
        (dict(plan_kind="converse", first_reply=True, answering=True), ["duvida", "conducao"]),
        (dict(plan_kind="ask_field", first_reply=True, scheduling=True, collecting=True), ["agendamento"]),
        (dict(plan_kind="ask_field", collecting=True), ["conducao"]),
        (dict(plan_kind="answer_and_resume", answering=True, collecting=True), ["duvida", "conducao"]),
        (dict(plan_kind="handoff", scheduling=True, answering=True), ["transferencia"]),
        (dict(plan_kind="farewell"), ["encerramento"]),
        (dict(plan_kind="confirm_completion", scheduling=True), ["encerramento", "agendamento"]),
    ],
)
def test_momentos_do_turno(kw, expected):
    base = dict(plan_kind=None, first_reply=False, scheduling=False, answering=False, collecting=False)
    assert cb.moments(**{**base, **kw}) == expected


def _blocks():
    return [
        {"id": "p1", "source": "persona", "kind": "identidade", "when": [], "text": "Bia", "heading": None},
        {
            "id": "p2",
            "source": "persona",
            "kind": "orientacao",
            "when": ["abertura"],
            "text": "abre",
            "heading": "## A",
        },
        {
            "id": "p3",
            "source": "persona",
            "kind": "orientacao",
            "when": ["agendamento", "duvida"],
            "text": "marca",
            "heading": "## A",
        },
        {
            "id": "p4",
            "source": "persona",
            "kind": "orientacao",
            "when": ["duvida"],
            "text": "preço",
            "heading": "## B",
        },
        {"id": "e1", "source": "company", "kind": "regra", "when": [], "text": "regra", "heading": None},
    ]


def test_situational_deixa_as_de_assunto_para_a_busca():
    blocks = _blocks()
    assert [b["id"] for b in cb.situational(blocks, ["abertura", "duvida"])] == ["p2"]
    assert [b["id"] for b in cb.situational(blocks, ["agendamento"])] == ["p3"]
    assert cb.situational(blocks, ["duvida"]) == []
    assert [b["id"] for b in cb.topical(blocks)] == ["p3", "p4"]
    assert [b["id"] for b in cb.always(blocks)] == ["p1", "e1"]


def test_render_titulo_uma_vez_e_order_na_ordem_do_texto():
    blocks = _blocks()
    chosen = cb.order([blocks[3], blocks[1], blocks[2], blocks[1]], blocks)
    assert [b["id"] for b in chosen] == ["p2", "p3", "p4"]
    assert cb.render(chosen) == "## A\nabre\nmarca\n## B\npreço"
