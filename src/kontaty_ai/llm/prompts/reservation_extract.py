"""Extrai campos de um pedido de reserva (voucher, print, ditado, e-mail)."""

VERSION = "reservation_extract@4"

LINGUA = {"pt": "português", "en": "inglês", "es": "espanhol", "fr": "francês", "de": "alemão"}

# Gemini responseSchema: strings vazias = ausência (parse vira null).
SCHEMA = {
    "type": "object",
    "properties": {
        "data": {"type": "string"},
        "passeio": {"type": "string"},
        "embarque": {"type": "string"},
        "ponto": {"type": "string"},
        "hotel": {"type": "string"},
        "quarto": {"type": "string"},
        "horario": {"type": "string"},
        "nome": {"type": "string"},
        "sobrenome": {"type": "string"},
        "documento": {"type": "string"},
        "nascimento": {"type": "string"},
        "idioma": {"type": "string"},
        "email": {"type": "string"},
        "pais": {"type": "string"},
        "whatsapp": {"type": "string"},
        "passageiros": {
            "type": "object",
            "properties": {
                "adulto": {"type": "integer"},
                "jovem": {"type": "integer"},
                "crianca": {"type": "integer"},
                "idoso": {"type": "integer"},
                "infantil": {"type": "integer"},
            },
            "required": ["adulto", "jovem", "crianca", "idoso", "infantil"],
        },
        "acompanhantes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "nome": {"type": "string"},
                    "sobrenome": {"type": "string"},
                    "documento": {"type": "string"},
                    "nascimento": {"type": "string"},
                    "faixa": {"type": "string"},
                },
                "required": ["nome", "sobrenome", "documento", "nascimento", "faixa"],
            },
        },
        "observacoes": {"type": "string"},
        "duvidas": {"type": "array", "items": {"type": "string"}},
        "incertos": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "campo": {"type": "string"},
                    "lido": {"type": "string"},
                    "motivo": {"type": "string"},
                    "opcoes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["campo", "lido", "motivo", "opcoes"],
            },
        },
        "tem_passageiros": {"type": "boolean"},
    },
    "required": [
        "data",
        "passeio",
        "embarque",
        "ponto",
        "hotel",
        "quarto",
        "horario",
        "nome",
        "sobrenome",
        "documento",
        "nascimento",
        "idioma",
        "email",
        "pais",
        "whatsapp",
        "passageiros",
        "acompanhantes",
        "observacoes",
        "duvidas",
        "incertos",
        "tem_passageiros",
    ],
}


def system(hoje: str, passeios: list[str], pontos: list[str], voz: bool, tem_arquivo: bool, lingua: str) -> str:
    lng = LINGUA.get(lingua, "português")
    linhas = [
        f"Você extrai dados de pedidos de reserva para a Rio 40° Graus Turismo (receptivo no Rio de Janeiro). Hoje é {hoje}.",
        "Os anexos são o documento enviado (foto, print de WhatsApp, voucher, PDF)." if tem_arquivo else "",
        (
            "O texto é a transcrição de um atendente ditando a reserva. Converta números, datas e horários "
            'falados por extenso, e-mails falados ("arroba" = @, "ponto" = .) e telefones ditados em dígitos. '
            "Nome de passeio ou hotel mal transcrito: deixe o campo vazio e registre em incertos."
            if voz
            else ""
        ),
        "Responda somente com o JSON pedido. Campos sem informação: string vazia (\"\"). Nunca invente dados de pessoa.",
        f"incertos: se ilegível/ambíguo, NÃO preencha o campo (deixe vazio) e registre aqui. Motivo em {lng}.",
        "Datas numéricas em pt/es/fr/de são DD/MM. data do passeio e nascimento: AAAA-MM-DD.",
        (
            "passeio: escolha EXATAMENTE um nome da lista abaixo. Aceite apelido, abreviação e erro de digitação. "
            "Priorize o DESTINO/lugar do texto: \"angra\", \"angra premio\", \"angra dos reis\" → só itens cujo "
            'nome contenha Angra (não confunda "premio" com produtos "Premium" de outro destino). '
            '"cristo" → Cristo; "sugar loaf"/"pao" → Pão de Açúcar. '
            "Se vários da lista forem plausíveis para o mesmo destino, deixe passeio vazio e registre em incertos "
            '(campo "passeio", lido = trecho do texto, opcoes = só nomes EXATOS da lista desse destino). '
            f"Lista: {' | '.join(passeios) if passeios else '(lista vazia)'}"
        ),
        (
            'embarque: "hotel" se houver hotel; "ponto" se for um destes pontos '
            f"(copie o nome em ponto): {' | '.join(pontos) if pontos else '(lista vazia)'}. Senão vazio."
        ),
        "horario: HH:MM. pais: ISO-2. whatsapp: +55...",
        (
            "idioma (guia/atendimento): pt|en|es|fr|it|de. Em voucher/foto da Rio 40°, há bandeiras "
            "(Brasil=pt, Espanha=es, EUA/UK=en, etc.): se houver X, marca, círculo ou check em UMA bandeira, "
            "preencha idioma com o código dela — NÃO deixe vazio e NÃO registre isso em incertos. "
            "Só use incertos(idioma) se duas bandeiras estiverem marcadas ou a marca estiver ilegível. "
            "Sem bandeira/marca e sem texto de idioma: deixe idioma vazio (não invente pt)."
        ),
        "Faixas: adulto 22–59, jovem 11–21, crianca 5–10, idoso 60+, infantil 0–4.",
        "tem_passageiros: true só se a contagem vier do documento; senão false e zere passageiros.",
        f"observacoes e duvidas (até 3) em {lng}.",
    ]
    return "\n".join(l for l in linhas if l)
