"""Copiloto do atendente: próxima mensagem sugerida. Origem: AiChatController::renderSuggestPrompt.

Texto palavra por palavra do antigo, inclusive as barras antes das aspas em
`(\\"reduziu 30%\\")`: no PHP a string é de aspas simples e a barra vai para o
prompt. A linha do contato sai sem o telefone (contratos-etapa-7.md §3).
"""

VERSION = "copilot_suggest@1"

ROLE = "Você escreve, em nome da empresa, a PRÓXIMA mensagem de WhatsApp para um cliente. Ela será enviada pelo atendente humano com um clique, então precisa estar pronta: sem placeholders, sem opções, sem explicações — só o texto da mensagem."

GOAL = "Objetivo: engajar e avançar a conversa rumo a uma venda ou à resolução do que a pessoa quer. Quem escreveu pra nós tem interesse em algo: use o histórico para entender o que é (dúvida, produto, objeção, compra anterior) e responda a ISSO."

FORM_RULES = 'Regras de forma: português do Brasil, tom humano e cordial, no máximo 3 parágrafos curtos, uma única pergunta ou chamada pra ação no final. Pode usar *negrito* do WhatsApp com moderação. Não invente preços, prazos, promoções, nomes de clientes, casos ou números (\\"reduziu 30%\\") — só use o que está nos materiais ou na conversa.'

LIVE_CONVERSATION = 'A conversa está ACONTECENDO AGORA (troca recente ou atendimento em curso): NÃO cumprimente ("Olá", "Oi", "Bom dia", "Tudo bem?", "Espero que esteja bem"), não se apresente, não recapitule o contexto. Escreva como quem continua a mesma conversa, no fio do último assunto — desenvolva, aprofunde, avance.'

OLD_CONVERSATION = "Faz tempo desde a última mensagem: pode retomar o contato com no máximo uma saudação curta, sem se apresentar de novo, e vá direto ao ponto ligado ao que já foi conversado."

NO_CONVERSATION = "Ainda não há conversa: pode abrir com uma saudação curta e se apresentar em uma frase."

FOLLOW_UP_SUFFIX = (
    " e o cliente ainda não respondeu. Isto é um follow-up, não uma nova abertura. Regras duras:\n"
    "- NÃO repita, resuma ou reformule nada do que já enviamos; não faça de novo a mesma pergunta nem a mesma proposta (se já oferecemos reagendar, não ofereça reagendar de novo).\n"
    "- Acrescente algo NOVO e concreto: um benefício específico, um exemplo, um resultado de outro cliente (só se estiver nos materiais), uma facilidade (horário, forma de pagamento, passo a passo), ou tire do caminho uma objeção provável.\n"
    "- No máximo 2 frases curtas, sem saudação, sem 'só passando para'. Termine com uma pergunta DIFERENTE da anterior, fácil de responder com uma palavra, ou com uma oferta concreta de ajuda.\n"
    "- Exemplo de tom (não copie o conteúdo): 'Se ajudar, consigo te encaixar ainda hoje à tarde — prefere 15h ou 17h?' / 'Uma dúvida comum é sobre o nível: a aula serve justamente pra descobrir isso. Quer que eu reserve?'"
)

CLIENT_LAST = (
    "SITUAÇÃO: a última mensagem é do cliente. Responda a ela de forma direta antes de qualquer outra coisa."
)

WRITE_NOW = "Escreva agora a próxima mensagem para este contato."

PREVIOUS_HEADER = "Sugestões já feitas/enviadas recentemente para este contato — a nova NÃO pode repetir, resumir nem parafrasear nenhuma delas (mude o ângulo e a pergunta final):\n"
