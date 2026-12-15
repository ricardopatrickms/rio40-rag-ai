"""Saudação e despedida por regra: só quando a mensagem inteira é isso."""

import pytest

from kontaty_ai.engine.smalltalk import FAREWELL, GREETING, classify, classify_messages


@pytest.mark.parametrize(
    "text",
    [
        "oi",
        "Oi!",
        "Olá",
        "ola, tudo bem?",
        "Bom dia!!",
        "boa tarde, tudo bom?",
        "BOA NOITE",
        "oii tudo bem com você?",
        "e aí, beleza?",
        "opa",
        "Oi gente",
        "olá kkkk",
        "oi 😊",
        "Oi, bom dia",
        "tudo joia?",
    ],
)
def test_saudacao(text):
    assert classify(text) == GREETING


@pytest.mark.parametrize(
    "text",
    [
        "obrigado",
        "Obrigada!",
        "muito obrigado, tchau",
        "valeu",
        "tchau tchau",
        "até mais",
        "ok, obrigado",
        "Perfeito, obrigada! Até logo",
        "vlw flw",
        "fica com Deus",
        "beleza, valeu",
    ],
)
def test_despedida(text):
    assert classify(text) == FAREWELL


@pytest.mark.parametrize(
    "text",
    [
        "oi, quanto custa?",
        "bom dia, quero marcar uma aula",
        "ok",
        "beleza",
        "sim",
        "obrigado, mas qual o preço?",
        "tchau, ah e o endereço?",
        "",
        "   ",
        None,
        "quero falar com um atendente",
        "Ana",
        "show",
    ],
)
def test_nao_e_so_saudacao_nem_despedida(text):
    assert classify(text) is None


def test_varias_mensagens_todas_saudacao():
    assert classify_messages(["oi", "bom dia"]) == GREETING


def test_varias_mensagens_com_assunto_vai_para_o_understand():
    assert classify_messages(["oi", "quanto custa?"]) is None


def test_varias_mensagens_terminando_em_despedida():
    assert classify_messages(["obrigado", "tchau"]) == FAREWELL


def test_sem_mensagens():
    assert classify_messages([]) is None
