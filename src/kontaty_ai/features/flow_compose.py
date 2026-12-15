"""Mensagem de um passo de fluxo escrita pela IA (FlowStepComposer::composeWithAi)."""

from typing import Any

from kontaty_ai.contracts.v1.flows import FlowComposeRequest
from kontaty_ai.features.base import Prepared, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import flow_compose as prompt

FEATURE = "flow_compose"
PROMPT_VERSION = prompt.VERSION


def system_prompt(req: FlowComposeRequest) -> str:
    sections = [prompt.ROLE, f"O lead se chama: {req.lead_first_name}."]

    # Campos da planilha viram contexto pra IA personalizar de verdade.
    fields = "\n".join(f"- {f.label}: {f.value}" for f in req.lead_fields if f.value.strip() != "")
    if fields != "":
        sections.append(f"DADOS DO LEAD:\n{fields}")

    sections.extend(req.company_sections)

    # `filled()` do Laravel: texto só com espaços conta como vazio.
    if req.campaign_context is not None and req.campaign_context.strip() != "":
        sections.append(f"CONTEXTO DA CAMPANHA (produto/oferta):\n{req.campaign_context}")

    sections.append(f"INSTRUÇÃO DESTE PASSO DO FLUXO:\n{req.step_instruction}")
    sections.append(prompt.FINAL_RULE)
    return "\n\n".join(sections)


def messages(req: FlowComposeRequest) -> list[dict[str, Any]]:
    if not req.history:
        return [text_message(prompt.OPENING)]
    return [text_message(m.text.strip(), m.role) for m in req.history]


def build(req: FlowComposeRequest) -> Prepared:
    system = system_prompt(req)
    contents = messages(req)
    call = ModelCall(system=system, contents=contents, temperature=0.6)
    trace_input = {
        "system": system,
        "messages": [{"role": c["role"], "text": c["parts"][0]["text"]} for c in contents],
    }
    return Prepared(call=call, trace_input=trace_input, known_names=(req.lead_first_name,))


def parse(_: FlowComposeRequest, result: GenerationResult) -> dict[str, Any]:
    return {"text": result.text.strip()}
