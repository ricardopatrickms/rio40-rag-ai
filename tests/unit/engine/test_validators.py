"""Validadores de campo (contrato 5, seção 5): válidos e inválidos por tipo."""

from datetime import datetime

import pytest

from kontaty_ai.engine.validators import ValidationContext, cnpj_ok, cpf_ok, exact, validate
from tests.engine_factory import SLOTS

NOW = datetime.fromisoformat("2026-12-06T10:00:00-03:00")  # um domingo
CTX = ValidationContext(now=NOW)


@pytest.mark.parametrize(
    "type_, raw, expected",
    [
        ("text", "  quero uma loja  ", "quero uma loja"),
        ("name", "Ana", "Ana"),
        ("name", "  maria   da silva ", "maria da silva"),
        ("name", "José D'Ávila", "José D'Ávila"),
        ("email", "Ana.Souza@Exemplo.com.br", "ana.souza@exemplo.com.br"),
        ("email", "<ana@x.com>", "ana@x.com"),
        ("phone", "(11) 98765-4321", "+5511987654321"),
        ("phone", "11 3456-7890", "+551134567890"),
        ("phone", "+55 21 99876-5432", "+5521998765432"),
        ("phone", "011987654321", "+5511987654321"),
        ("phone", "+1 650 253 0000", "+16502530000"),
        ("cpf", "529.982.247-25", "529.982.247-25"),
        ("cpf", "52998224725", "529.982.247-25"),
        ("cnpj", "11.222.333/0001-81", "11.222.333/0001-81"),
        ("cnpj", "11222333000181", "11.222.333/0001-81"),
        ("cep", "01310-100", "01310-100"),
        ("cep", "01310100", "01310-100"),
        ("date", "amanhã", "2026-12-07"),
        ("date", "15/03", "2027-03-15"),
        ("date", "terça", "2026-12-08"),
        ("date", "terça-feira", "2026-12-08"),
        ("date", "depois de amanhã", "2026-12-08"),
        ("date", "dia 20", "2026-12-20"),
        ("date", "dia 2", "2027-01-02"),
        ("date", "hoje", "2026-12-06"),
        ("number", "42", "42"),
        ("number", "1.234,50", "1234.5"),
        ("number", "R$ 5.000", "5000"),
        ("number", "-3", "-3"),
        ("boolean", "Sim!", "sim"),
        ("boolean", "pode ser", "sim"),
        ("boolean", "Não", "não"),
        ("boolean", "nao quero", "não"),
        ("url", "https://kontaty.com.br/x", "https://kontaty.com.br/x"),
        ("url", "www.loja.com", "https://www.loja.com"),
        ("url", "loja.com.br", "https://loja.com.br"),
    ],
)
def test_validos(type_, raw, expected):
    ok, value, error = validate(type_, raw, CTX)
    assert ok, error
    assert value == expected


@pytest.mark.parametrize(
    "type_, raw, reason",
    [
        ("text", "   ", "veio vazio"),
        ("name", "A", "nome muito curto"),
        ("name", "Ana 2", "nome não leva números"),
        ("name", "quanto custa? me diz", "não parece um nome"),
        ("email", "ana.x.com", "faltou o @"),
        ("email", "ana@x", "formato inválido"),
        ("email", "ana@@x.com", "formato inválido"),
        ("phone", "98765-4321", "faltou o DDD"),
        ("phone", "123", "quantidade de dígitos errada"),
        ("phone", "meu numero", "telefone só com números"),
        ("phone", "(00) 98765-4321", "DDD ou número inválido"),
        ("cpf", "529.982.247-24", "os dígitos verificadores não batem"),
        ("cpf", "111.111.111-11", "os dígitos verificadores não batem"),
        ("cpf", "1234", "o CPF tem 11 números"),
        ("cpf", "abc", "CPF só com números"),
        ("cnpj", "11.222.333/0001-80", "os dígitos verificadores não batem"),
        ("cnpj", "00.000.000/0000-00", "os dígitos verificadores não batem"),
        ("cnpj", "123", "o CNPJ tem 14 números"),
        ("cep", "0131", "o CEP tem 8 números"),
        ("date", "quando der", "não reconheci a data"),
        ("date", "dia 40", "dia inválido"),
        ("number", "muitos", "não é um número"),
        ("boolean", "talvez", "responda sim ou não"),
        ("url", "não tenho", "não parece um link"),
        ("slot", "terça às 18h", "sem horários livres agora"),
    ],
)
def test_invalidos(type_, raw, reason):
    ok, value, error = validate(type_, raw, CTX)
    assert not ok and value is None
    assert error == reason


@pytest.mark.parametrize(
    "raw, ok",
    [("10", True), ("1", False), ("99", True), ("100", False)],
)
def test_numero_com_min_e_max(raw, ok):
    ctx = ValidationContext(min=2, max=99)
    assert validate("number", raw, ctx)[0] is ok


def test_texto_com_max_length():
    assert validate("text", "abcdef", ValidationContext(max_length=5)) == (
        False,
        None,
        "passou de 5 caracteres",
    )


OPTIONS = ValidationContext(options=["Plano Básico", "Plano Anual", "Empresarial"])


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("plano basico", "Plano Básico"),
        ("PLANO ANUAL", "Plano Anual"),
        ("empresarial!", "Empresarial"),
        ("2", "Plano Anual"),
        ("quero o plano anual por favor", "Plano Anual"),
    ],
)
def test_opcao_sem_acento_e_caixa(raw, expected):
    assert validate("option", raw, OPTIONS) == (True, expected, None)


@pytest.mark.parametrize("raw", ["plano", "4", "o básico ou o anual", ""])
def test_opcao_invalida(raw):
    assert validate("option", raw, OPTIONS)[0] is False


SLOT_CTX = ValidationContext(slots=SLOTS)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (SLOTS[0]["start"], SLOTS[0]["start"]),
        ("2026-12-09T13:00:00+00:00", SLOTS[1]["start"]),
        ("Terça-feira 08/12 às 18h00", SLOTS[0]["start"]),
        ("1", SLOTS[0]["start"]),
        (f"[{SLOTS[1]['start']}]", SLOTS[1]["start"]),
        (f"o horário [{SLOTS[0]['start']}] por favor", SLOTS[0]["start"]),
    ],
)
def test_slot_so_da_lista(raw, expected):
    assert validate("slot", raw, SLOT_CTX) == (True, expected, None)


@pytest.mark.parametrize("raw", ["2026-12-08T19:00:00-03:00", "sexta às 9h", "3", "2026-12-08T18:00:00"])
def test_slot_fora_da_lista(raw):
    assert validate("slot", raw, SLOT_CTX) == (False, None, "esse horário não está entre os livres")


def test_tipo_desconhecido_vale_como_texto():
    assert validate("inventado", "oi", CTX) == (True, "oi", None)


def test_valor_nulo():
    assert validate("email", None, CTX)[0] is False


def test_digitos_verificadores():
    assert cpf_ok("52998224725") and not cpf_ok("52998224726")
    assert cnpj_ok("11222333000181") and not cnpj_ok("11222333000182")


# Atalho (mensagem inteira = valor) -----------------------------------------------------


@pytest.mark.parametrize(
    "type_, raw, ctx, expected_ok",
    [
        ("cpf", "529.982.247-25", CTX, True),
        ("cpf", "529.982.247-24", CTX, False),  # do tipo, mas inválido: sem IA também
        ("email", "ana@x.com", CTX, True),
        ("phone", "(11) 98765-4321", CTX, True),
        ("cep", "01310-100", CTX, True),
        ("date", "15/03", CTX, True),
        ("number", "42", CTX, True),
        ("boolean", "sim", CTX, True),
        ("option", "plano anual", OPTIONS, True),
        ("option", "1", OPTIONS, True),
        ("slot", "terça-feira 08/12 às 18h00", SLOT_CTX, True),
        ("url", "loja.com.br", CTX, True),
    ],
)
def test_exato_reconhece(type_, raw, ctx, expected_ok):
    result = exact(type_, raw, ctx)
    assert result is not None and result[0] is expected_ok


@pytest.mark.parametrize(
    "type_, raw, ctx",
    [
        ("cpf", "meu cpf é 529.982.247-25", CTX),
        ("email", "meu email é ana@x.com", CTX),
        ("name", "Ana", CTX),
        ("text", "qualquer coisa", CTX),
        ("boolean", "acho que sim, mas quanto custa?", CTX),
        ("option", "quero o plano anual", OPTIONS),
        ("slot", "pode ser terça?", SLOT_CTX),
        ("date", "amanhã", CTX),
        ("cpf", "529.982.247-25\nquanto custa?", CTX),
    ],
)
def test_exato_manda_para_o_understand(type_, raw, ctx):
    assert exact(type_, raw, ctx) is None
