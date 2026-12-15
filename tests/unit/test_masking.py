from kontaty_ai.observability.masking import (
    mask_text,
    mask_value,
    reset_known_names,
    set_known_names,
)

# Corpus com dado pessoal em formatos que aparecem no WhatsApp. Usado também
# no teste de privacidade do exportador (test_privacy_export.py).
PII_CORPUS = [
    "Meu CPF é 123.456.789-09 e o da empresa 12.345.678/0001-95",
    "cpf 12345678909, cnpj 12345678000195",
    "me manda no joao.silva+teste@gmail.com por favor",
    "WhatsApp (11) 98765-4321 ou +55 11 98765-4321 ou 11987654321",
    "fixo 11 3456-7890",
    "cartão 4111 1111 1111 1111 validade 12/30",
    "CEP 01310-100, Rua Augusta, 1500, apto 12",
    "moro na Av. Paulista nº 1000",
    "entra aqui https://meet.google.com/abc-defg-hij?authuser=0",
    "Oi, aqui é a Maria José da Conceição",
]

LEAKS = [
    "123.456.789-09",
    "12345678909",
    "12.345.678/0001-95",
    "12345678000195",
    "joao.silva",
    "98765-4321",
    "11987654321",
    "3456-7890",
    "4111 1111",
    "01310-100",
    "Augusta, 1500",
    "Paulista nº 1000",
    "meet.google.com",
    "Maria",
    "Conceição",
]


def test_corpus_inteiro_sai_sem_dado_pessoal() -> None:
    token = set_known_names(["Maria José da Conceição", "Mari ❤️"])
    try:
        masked = " | ".join(mask_text(t) for t in PII_CORPUS)
    finally:
        reset_known_names(token)
    for leak in LEAKS:
        assert leak not in masked, leak
    for marker in (
        "[CPF]",
        "[CNPJ]",
        "[EMAIL]",
        "[TELEFONE]",
        "[CARTAO]",
        "[CEP]",
        "[ENDERECO]",
        "[LINK]",
        "[NOME]",
    ):
        assert marker in masked, marker


def test_numero_que_nao_e_cartao_nao_vira_cartao() -> None:
    # 16 dígitos que não passam no Luhn: não é cartão (pode ser pedido).
    assert "[CARTAO]" not in mask_text("pedido 1234 5678 9012 3456")


def test_texto_comum_passa_intacto() -> None:
    text = "Quero saber o preço do curso de inglês para 2027, tem turma às 19h?"
    assert mask_text(text, names=[]) == text


def test_campo_sensivel_vira_marcador_mesmo_sem_padrao() -> None:
    masked = mask_value({"campos": {"renda": "uns 5 mil", "cidade": "Recife"}}, frozenset({"renda"}))
    assert masked == {"campos": {"renda": "[CAMPO:renda]", "cidade": "Recife"}}
