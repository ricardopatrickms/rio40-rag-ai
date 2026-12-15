"""Copiloto do atendente: chat sobre o contato (AiChatController::chat)."""

from typing import Any

from kontaty_ai.contracts.v1.copilot import CopilotChatRequest, Material
from kontaty_ai.features.base import Prepared, php_truthy, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import copilot_chat as prompt

FEATURE = "copilot_chat"
PROMPT_VERSION = prompt.VERSION


def render_materials(materials: list[Material]) -> str:
    """`### {title} [{category}]\\n{content}`, sem a categoria quando vazia."""
    return "\n\n".join(
        f"### {m.title}" + (f" [{m.category}]" if php_truthy(m.category) else "") + f"\n{m.content}"
        for m in materials
    )


def system_prompt(req: CopilotChatRequest) -> str:
    sections = [prompt.ROLE_1, prompt.ROLE_2, prompt.ROLE_3]
    sections.extend(req.company_sections)
    if php_truthy(req.triage_script):
        sections.append(prompt.TRIAGE_HEADER + str(req.triage_script))
    if req.materials:
        sections.append(prompt.MATERIALS_HEADER + render_materials(req.materials))

    # Sem o telefone, que não sai do Laravel (contratos-etapa-7.md §2).
    name = req.contact.name if php_truthy(req.contact.name) else "sem nome"
    sections.append(f"Contato atual: {name}. Status: {req.contact.status or ''}.")

    if req.conversation:
        sections.append(
            prompt.CONVERSATION_HEADER + "\n".join(f"{m.who}: {m.text}" for m in req.conversation)
        )
    return "\n\n".join(sections)


def messages(req: CopilotChatRequest) -> list[dict[str, Any]]:
    return [text_message(m.text, m.role) for m in req.history] + [text_message(req.message)]


def build(req: CopilotChatRequest) -> Prepared:
    system = system_prompt(req)
    contents = messages(req)
    # Temperatura e limite do GeminiService::generate (0,6 e 2048).
    call = ModelCall(system=system, contents=contents, temperature=0.6)
    trace_input = {
        "system": system,
        "messages": [{"role": c["role"], "text": c["parts"][0]["text"]} for c in contents],
        "knowledge_mode": req.knowledge_mode,
        "materials": len(req.materials),
    }
    names = (req.contact.name,) if req.contact.name else ()
    return Prepared(call=call, trace_input=trace_input, known_names=names)


def parse(_: CopilotChatRequest, result: GenerationResult) -> dict[str, Any]:
    return {"text": result.text.strip()}
