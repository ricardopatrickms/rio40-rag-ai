"""Observação da equipe vira orientação do agente (AgentTrainingController::interpret)."""

from typing import Any

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.contracts.v1.training import InterpretRequest
from kontaty_ai.features.base import Prepared, php_truthy, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import training_interpret as prompt

FEATURE = "training_interpret"
PROMPT_VERSION = prompt.VERSION


def user_text(req: InterpretRequest) -> str:
    return (
        (f"O agente tinha perguntado: «{req.before}»\n" if php_truthy(req.before) else "")
        + (f"O cliente disse: «{req.question}»\n" if php_truthy(req.question) else "")
        + (f"O agente respondeu: «{req.reply}»\n" if php_truthy(req.reply) else "")
        + f"Observação da equipe: «{req.observation}»"
    )


def build(req: InterpretRequest) -> Prepared:
    text = user_text(req)
    # GeminiService::generateStructured: temperatura 0,4, até 2048 tokens.
    call = ModelCall(
        system=prompt.SYSTEM, contents=[text_message(text)], temperature=0.4, response_schema=prompt.SCHEMA
    )
    return Prepared(call=call, trace_input={"text": text})


def parse(_: InterpretRequest, result: GenerationResult) -> dict[str, Any]:
    data = result.data or {}
    tipo = data.get("tipo")
    orientacao = data.get("orientacao")
    # Mesma régua do Laravel (fromRemote): orientação preenchida e tipo conhecido.
    if tipo not in ("fala", "situacao") or not isinstance(orientacao, str) or orientacao.strip() == "":
        raise ServiceError(502, "llm_invalid_output", "Gemini devolveu interpretação fora do esquema", False)
    gatilho = data.get("gatilho")
    return {"gatilho": gatilho if isinstance(gatilho, str) else "", "tipo": tipo, "orientacao": orientacao}
