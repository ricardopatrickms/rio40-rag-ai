"""Lê "Colegas que vendem com você" (texto livre) e compara os nomes com quem já está cadastrado no hotel."""

VERSION = "colleagues_check@1"

# Gemini responseSchema: strings vazias = ausência (parse vira null).
SCHEMA = {
    "type": "object",
    "properties": {
        "colegas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "linha": {"type": "integer"},
                    "nome": {"type": "string"},
                    "cpf": {"type": "string"},
                    "whatsapp": {"type": "string"},
                    "email": {"type": "string"},
                    "parecidos": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["linha", "nome", "cpf", "whatsapp", "email", "parecidos"],
            },
        },
    },
    "required": ["colegas"],
}


def system() -> str:
    return "\n".join(
        [
            "Você confere a lista de colegas que um vendedor de hotel escreveu no cadastro da Rio 40° Graus Turismo.",
            "Cada item de LINHAS é um colega, escrito livremente (nome, CPF, WhatsApp, e-mail, em qualquer ordem e formato).",
            "Para cada linha devolva um item com o mesmo número de linha e:",
            "- nome: o nome da pessoa como escrito (sem cargo nem apelido entre parênteses quando houver nome);",
            "- cpf: só os 11 dígitos, se houver um CPF (pode vir com espaços, pontos ou traços);",
            "- whatsapp: só os dígitos do telefone, com DDD (e DDI, se escrito);",
            "- email: o e-mail, se houver;",
            "- parecidos: refs de PESSOAS que provavelmente são a mesma pessoa da linha.",
            "Marque como parecido: mesmo nome com erro de digitação ou sem acento; apelido ou diminutivo do mesmo nome (Zé = José,",
            "Bia = Beatriz); nome incompleto que bate com o nome completo (só o primeiro nome vale quando uma única pessoa da lista",
            "tem esse primeiro nome). Não marque quando os sobrenomes escritos forem diferentes.",
            "Nunca invente dados: campo sem informação = string vazia; sem parecidos = lista vazia. Use só refs da lista PESSOAS.",
            "Responda somente com o JSON pedido.",
        ]
    )
