"""Pedaços do material: divisão, sobreposição, prefixo, Treinamento, arquivo e limites."""

import pytest

from kontaty_ai.rag.chunker import (
    ATTACHMENT_LINE,
    MAX_CHUNKS,
    TooManyChunks,
    build_chunks,
    material_text,
    training_quote,
)

SIZE = 1200
OVERLAP = 150


def _chunks(
    content: str, *, title: str = "Planos", category: str | None = None, desc: str | None = None, **kw
):
    return build_chunks(
        title=title,
        category=category,
        content=content,
        attachment_description=desc,
        chunk_size=kw.get("size", SIZE),
        chunk_overlap=kw.get("overlap", OVERLAP),
    )


def _sentences(n: int) -> str:
    return " ".join(f"Frase número {i} do material sobre planos e preços." for i in range(n))


def test_material_curto_vira_um_pedaco_com_prefixo_de_documento() -> None:
    chunks = _chunks("O plano básico custa R$ 99 por mês.")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.chunk_id == 0
    assert c.text == "O plano básico custa R$ 99 por mês."
    assert c.embed_text == "title: Planos | text: O plano básico custa R$ 99 por mês."


def test_material_longo_e_dividido_com_limite_e_sobreposicao() -> None:
    text = _sentences(120)
    chunks = _chunks(text)
    assert len(chunks) > 3
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert all(len(c.text) <= SIZE for c in chunks)
    # Sobreposição: o começo de cada pedaço já apareceu no fim do anterior.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.text[:40] in prev.text
    # Nada se perdeu: toda frase está em algum pedaço.
    for i in (0, 57, 119):
        assert any(f"Frase número {i} " in c.text for c in chunks)
    # O ". " fica no fim da frase, não no começo do pedaço seguinte.
    assert not any(c.text.startswith(".") for c in chunks)
    assert all(c.embed_text == f"title: Planos | text: {c.text}" for c in chunks)


def test_paragrafo_e_separador_preferido() -> None:
    a, b = "A" * 700, "B" * 700
    chunks = _chunks(f"{a}\n\n{b}")
    assert [c.text for c in chunks] == [a, b]


def test_texto_sem_espaco_nao_vira_pedaco_gigante() -> None:
    chunks = _chunks("x" * 5000)
    assert all(len(c.text) <= SIZE for c in chunks)


def test_descricao_do_arquivo_e_acrescentada() -> None:
    assert (
        material_text("Tabela.", "Planilha com preços")
        == "Tabela.\n\nO que há no arquivo: Planilha com preços"
    )
    assert material_text("Tabela.", "  ") == "Tabela."
    assert material_text("Tabela.", None) == "Tabela."
    chunks = _chunks("Tabela.", desc="Planilha com preços")
    assert chunks[0].text == "Tabela." + ATTACHMENT_LINE + "Planilha com preços"


def test_material_vazio_gera_zero_pedacos() -> None:
    assert _chunks("") == []
    assert _chunks("   \n\n  ") == []
    # Só com a descrição do arquivo há o que buscar.
    assert len(_chunks("", desc="Foto do cardápio")) == 1


TRAINING = (
    "Quando o cliente disser algo como:\n«Quanto custa o plano anual?»\n\n"
    "Orientação da equipe (não é texto pronto: escreva a resposta com suas palavras):\n"
    + "Explique o desconto do anual. "
    * 80
)


def test_treinamento_e_um_pedaco_so_e_o_embedding_e_a_fala_do_cliente() -> None:
    chunks = _chunks(TRAINING, title="Quanto custa o plano anual?", category="Treinamento")
    assert len(chunks) == 1
    assert len(TRAINING) > SIZE  # mesmo maior que o pedaço, não divide
    assert chunks[0].text == TRAINING.strip()
    assert chunks[0].embed_text == "title: Quanto custa o plano anual? | text: Quanto custa o plano anual?"


def test_treinamento_sem_aspas_usa_o_material_inteiro() -> None:
    chunks = _chunks("Em situações de desistência, ofereça a call.", title="T", category="Treinamento")
    assert chunks[0].embed_text == "title: T | text: Em situações de desistência, ofereça a call."


def test_treinamento_com_arquivo_guarda_a_descricao() -> None:
    chunks = _chunks(TRAINING, title="T", category="Treinamento", desc="Folheto")
    assert chunks[0].text.endswith(ATTACHMENT_LINE + "Folheto")
    assert "Folheto" not in chunks[0].embed_text


def test_fala_do_cliente() -> None:
    assert training_quote("a «primeira» b «segunda»") == "primeira"
    assert training_quote("«linha 1\nlinha 2»") == "linha 1\nlinha 2"
    assert training_quote("sem aspas") is None
    assert training_quote("«  »") is None


def test_categoria_parecida_nao_e_treinamento() -> None:
    chunks = _chunks("«oi» " + _sentences(60), category="treinamento")
    assert len(chunks) > 1


def test_mais_de_200_pedacos_e_recusado() -> None:
    text = _sentences(MAX_CHUNKS + 50)
    with pytest.raises(TooManyChunks):
        _chunks(text, size=60, overlap=0)


def test_material_de_ate_1200_caracteres_nao_e_cortado() -> None:
    """Cortado, a busca podia trazer só o fim de uma orientação, sem o começo."""
    from kontaty_ai.rag.chunker import WHOLE_MAX_CHARS, build_chunks

    text = ("Explique o curso em duas frases. " * 40)[: WHOLE_MAX_CHARS - 10]
    chunks = build_chunks(
        title="Situação",
        category=None,
        content=text,
        attachment_description=None,
        chunk_size=500,
        chunk_overlap=60,
    )
    assert len(chunks) == 1 and chunks[0].text == text.strip()
    longer = build_chunks(
        title="Situação",
        category=None,
        content=text + " Mais um trecho comprido para passar do limite de um pedaço só.",
        attachment_description=None,
        chunk_size=500,
        chunk_overlap=60,
    )
    assert len(longer) > 1
