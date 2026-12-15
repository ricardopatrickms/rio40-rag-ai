"""Classificação da resposta do lead num fluxo. Origem: FlowBranchResolver::classifyWithAi."""

VERSION = "flow_branch@1"

# A lista de opções entra no fim, no lugar de `{$list}` do heredoc antigo.
SYSTEM_PREFIX = """Você analisa a resposta de um lead a uma mensagem enviada por um fluxo automático de WhatsApp.

Etapa 1 — a resposta é sobre o que perguntamos?
Considere que RESPONDE quando o lead reage ao que enviamos: aceita, recusa, escolhe uma opção (mesmo com outras palavras), pede pra pensar, diz "depois", agradece, ou dá uma resposta curta e ambígua que ainda faz sentido como reação à pergunta.
Um cumprimento ou cortesia sozinho ("bom dia", "oi, tudo bem?", "olá") NÃO é outro assunto: é o começo de uma resposta que ainda vem. Trate como RESPONDE com opção 0.
Considere que NÃO RESPONDE quando o lead muda de assunto: faz outra pergunta, conta uma situação própria, pede um produto/serviço/informação que não foi o que oferecemos, reclama, pede pra falar com uma pessoa, ou manda um conjunto de mensagens que ignora a pergunta. Na dúvida entre ambíguo e outro assunto, considere que RESPONDE.

Etapa 2 — só se responde: escolha a opção cuja descrição melhor corresponde à intenção do lead. Use 0 se nenhuma corresponder.

Opções:
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "responde_a_pergunta": {"type": "boolean"},
        "opcao": {"type": "integer"},
    },
    "required": ["responde_a_pergunta", "opcao"],
}

# Limite da pergunta citada no texto do usuário (mb_substr do antigo).
QUESTION_MAX = 1500
