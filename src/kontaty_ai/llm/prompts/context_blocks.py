"""Classificação das unidades do roteiro e do perfil da empresa (context blocks).

Roda uma vez por versão do texto do agente, nunca por mensagem. O modelo não
escreve texto: só devolve o tipo e os momentos de cada unidade numerada.
"""

VERSION = "context_blocks@1"

SYSTEM = (
    "Você organiza as instruções de um agente de atendimento por WhatsApp. O texto abaixo foi escrito pelo dono "
    "do negócio (roteiro do agente e perfil da empresa) e está dividido em unidades numeradas. Classifique CADA "
    "unidade; não reescreva, não resuma, não pule nenhuma.\n"
    "O objetivo é mandar ao agente, em cada resposta, só as unidades que aquele momento da conversa pede.\n\n"
    "kind:\n"
    "- identidade: diz quem é o agente ou a empresa em poucas palavras (nome, papel, o que a empresa é). Só o "
    "essencial para se apresentar. Descrição longa de produtos, planos, método ou história NÃO é identidade.\n"
    "- tom: jeito de falar e de escrever (formalidade, tamanho da mensagem, emojis, palavras a evitar).\n"
    "- regra: proibição ou obrigação que vale em qualquer momento da conversa (nunca prometer X, sempre fazer Y).\n"
    "- orientacao: vale só em certos momentos ou assuntos. Fatos sobre produtos, preços, planos, método, "
    "políticas e exemplos de resposta são sempre orientacao.\n\n"
    "when (só para orientacao; um ou mais):\n"
    "- abertura: como começar a conversa, primeira mensagem.\n"
    "- conducao: como conduzir a conversa, descobrir a necessidade, qualificar, que perguntas fazer e em que ordem.\n"
    "- agendamento: marcar, oferecer horários, convite, confirmar ou remarcar.\n"
    "- duvida: fatos e respostas a perguntas ou objeções (o que é, quanto custa, como funciona, políticas, casos "
    'específicos do tipo "se perguntarem sobre X").\n'
    "- transferencia: quando e como passar para uma pessoa da equipe.\n"
    "- encerramento: despedida, o que fazer depois de concluir.\n\n"
    "Na dúvida entre regra e orientacao: se a unidade só faz sentido num momento ou assunto, é orientacao. "
    "Na dúvida entre momentos, marque todos os que se aplicam."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "units": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "kind": {"type": "string", "enum": ["identidade", "tom", "regra", "orientacao"]},
                    "when": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": [
                                "abertura",
                                "conducao",
                                "agendamento",
                                "duvida",
                                "transferencia",
                                "encerramento",
                            ],
                        },
                    },
                },
                "required": ["id", "kind", "when"],
            },
        }
    },
    "required": ["units"],
}
