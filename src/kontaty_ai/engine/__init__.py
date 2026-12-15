"""Motor de atendimento (etapa 6): um grafo LangGraph genérico que lê a config
do agente (contrato da etapa 5) e decide em código o que a IA só sugere.

Módulos puros (sem rede, testados com centenas de casos): `text`,
`validators`, `smalltalk`, `config`, `state`, `decide`, `templates`, `guard`,
`prompts`. Com rede: `understand`, `compose`, `retrieve`, `config_loader`,
`graph` e `runtime` (ciclo do turno, trava, idempotência e ponteiro aceito).
"""
