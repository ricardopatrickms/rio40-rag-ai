"""Classifica as unidades do roteiro e do perfil da empresa (uma vez por versão do texto)."""

from typing import Any

from kontaty_ai.contracts.v1.context_blocks import ContextBlocksRequest
from kontaty_ai.engine import context_blocks as cb
from kontaty_ai.features.base import Prepared, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import context_blocks as prompt

FEATURE = "context_blocks"
PROMPT_VERSION = prompt.VERSION


def user_text(req: ContextBlocksRequest) -> str:
    parts = []
    if req.objective.strip():
        parts.append("OBJETIVO DO AGENTE (só para você entender o negócio):\n" + req.objective.strip())
    for source, title, text in (
        ("persona", "ROTEIRO DO AGENTE", req.persona),
        ("company", "PERFIL DA EMPRESA", req.company_summary),
    ):
        units = cb.split_units(source, text)
        if not units:
            continue
        lines = []
        heading = None
        for u in units:
            if u.heading != heading:
                heading = u.heading
                if heading:
                    lines.append(f"(seção: {heading})")
            lines.append(f"[{u.id}] {u.text}")
        parts.append(f"{title}:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def build(req: ContextBlocksRequest) -> Prepared:
    text = user_text(req)
    call = ModelCall(
        system=prompt.SYSTEM,
        contents=[text_message(text)],
        temperature=0.0,
        max_output_tokens=8192,
        response_schema=prompt.SCHEMA,
    )
    return Prepared(call=call, trace_input={"text": text})


def parse(req: ContextBlocksRequest, result: GenerationResult) -> dict[str, Any]:
    labels = (result.data or {}).get("units")
    units = cb.all_units(req.persona, req.company_summary)
    return {"blocks": cb.normalize(labels if isinstance(labels, list) else None, units)}
