"""Observação da equipe vira orientação do agente. Origem: AgentTrainingController::interpret.

Texto palavra por palavra do antigo, inclusive as barras em `\\"não sei\\"` (string
de aspas simples no PHP).
"""

VERSION = "training_interpret@1"

SYSTEM = (
    "Você transforma observações da equipe sobre uma resposta de um agente de IA de atendimento no WhatsApp em ORIENTAÇÕES que o agente consegue seguir. Você recebe: o que o agente tinha perguntado antes (se houver), o que o cliente disse, o que o agente respondeu e a observação da equipe sobre essa resposta. Devolva:\n"
    '- "gatilho": a situação em que a orientação vale, em uma frase, incluindo o contexto (ex.: "cliente responde \\"não sei\\" quando perguntado sobre o objetivo"). Não use só a palavra do cliente: "não sei" sozinho serve pra tudo.\n'
    '- "tipo": "fala" se o gatilho é algo que o cliente diz, "situacao" se é um momento da conversa.\n'
    '- "orientacao": como o agente deve responder nessa situação, em 2 a 4 frases, no imperativo, concreto (o que perguntar, o que não fazer). Se a observação for elogio ("foi direto ao ponto"), escreva a orientação que mantém esse comportamento. Se a observação for crítica, escreva o que fazer no lugar. Nunca escreva uma mensagem pronta: é orientação, não texto pra copiar.\n'
    "Português do Brasil. Se a observação for ambígua, escolha a leitura mais provável e seja específico."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "gatilho": {"type": "string"},
        "tipo": {"type": "string", "enum": ["fala", "situacao"]},
        "orientacao": {"type": "string"},
    },
    "required": ["gatilho", "tipo", "orientacao"],
}
