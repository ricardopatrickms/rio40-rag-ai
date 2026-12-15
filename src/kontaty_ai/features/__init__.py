"""Funcionalidades sem estado da etapa 3: uma por módulo.

Cada módulo expõe `FEATURE`, `PROMPT_VERSION`, `build(req) -> Prepared` (monta
a chamada igual ao caminho antigo) e `parse(req, result) -> dict` (campos
próprios da resposta). `runner.run` junta tudo com o Langfuse e o consumo.
"""
