"""Revisão de uma conversa atendida pelo agente (AgentReviewer::review).

O Laravel continua validando cada achado (storeFinding): tipo conhecido,
material existente, arquivo que está na conversa. Aqui só se garante o
formato da resposta.
"""

from typing import Any

from kontaty_ai.api.errors import ServiceError
from kontaty_ai.contracts.v1.reviews import ReviewRequest
from kontaty_ai.features.base import Prepared, php_truthy, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall, php_int
from kontaty_ai.llm.prompts import review as prompt

FEATURE = "review"
PROMPT_VERSION = prompt.VERSION


def system_prompt(req: ReviewRequest) -> str:
    a = req.agent
    fields = (
        ", ".join(f.label + (" (obrigatório)" if f.required else "") for f in a.collect_fields)
        if a.collect_fields
        else "(nenhum)"
    )
    sections = [
        prompt.ROLE,
        prompt.TASK_PREFIX + str(req.max_findings) + prompt.TASK_SUFFIX,
        prompt.RULES,
        prompt.FINDING_TYPES,
        f'CONFIGURAÇÃO ATUAL DO AGENTE "{a.name}":',
        "OBJETIVO: " + (a.objective if php_truthy(a.objective) else "(vazio)"),
        "PERSONA E INSTRUÇÕES (o roteiro):\n" + (a.script if php_truthy(a.script) else "(vazio)"),
        "DADOS A COLETAR: " + fields,
        "CRITÉRIO DE QUALIFICAÇÃO: " + (a.qualify_criteria if php_truthy(a.qualify_criteria) else "(vazio)"),
        prompt.SYSTEM_DOES,
    ]
    if req.materials:
        sections.append(
            "MATERIAIS DO AGENTE:\n"
            + "\n\n".join(
                f"### {m.title}" + (f" [{m.category}]" if php_truthy(m.category) else "") + f"\n{m.content}"
                for m in req.materials
            )
        )
    if req.trained:
        sections.append(
            "ORIENTAÇÕES JÁ TREINADAS (não proponha orientação pra situação que já está aqui; se uma delas "
            'estiver errada ou contradizer o roteiro, aponte como "contradicao"):\n'
            + "\n\n".join(f"### {t.title}\n{t.content}" for t in req.trained)
        )
    if req.avoid:
        sections.append("NÃO REPITA ESTAS SUGESTÕES:\n" + "\n".join(req.avoid))
    return "\n\n".join(sections)


def build(req: ReviewRequest) -> Prepared:
    system = system_prompt(req)
    # GeminiService::generateStructured: temperatura 0,4.
    call = ModelCall(
        system=system,
        contents=[text_message(req.transcript)],
        temperature=0.4,
        max_output_tokens=prompt.MAX_OUTPUT_TOKENS,
        response_schema=prompt.SCHEMA,
    )
    trace_input = {"system": system, "transcript": req.transcript}
    return Prepared(call=call, trace_input=trace_input, known_names=tuple(req.known_names))


def parse(_: ReviewRequest, result: GenerationResult) -> dict[str, Any]:
    data = result.data or {}
    veredito, nota, achados = data.get("veredito"), data.get("nota"), data.get("achados")
    if (
        not isinstance(veredito, str)
        or nota is None
        or isinstance(nota, bool)
        or not isinstance(achados, list)
    ):
        raise ServiceError(502, "llm_invalid_output", "Gemini devolveu revisão fora do esquema", False)
    return {
        "veredito": veredito,
        # O Laravel também prende entre 1 e 5 ao gravar.
        "nota": max(1, min(5, php_int(nota))),
        "achados": [f for f in achados if isinstance(f, dict)],
    }
