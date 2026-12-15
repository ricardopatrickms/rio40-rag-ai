"""Resumo da conversa de um contato (ContactMemory::refreshIfNeeded)."""

from typing import Any

from kontaty_ai.contracts.v1.summaries import ContactMessage, ContactSummaryRequest
from kontaty_ai.features.base import Prepared, php_truthy, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import contact_memory as prompt

FEATURE = "contact_memory"
PROMPT_VERSION = prompt.VERSION
SUMMARY_MAX = 4000


def render(messages: list[ContactMessage]) -> str:
    """Linhas "[dd/mm HH:ii] Quem: texto" (ContactMemory::render)."""
    return "\n".join(
        f"[{m.at}] {'Nós' if m.from_ == 'us' else 'Cliente'}: {m.text.strip()}" for m in messages
    )


def user_text(req: ContactSummaryRequest) -> str:
    previous = f"Resumo até agora:\n{req.previous_summary}\n\n" if php_truthy(req.previous_summary) else ""
    return previous + "Mensagens novas (mais antiga primeiro):\n" + render(req.messages)


def build(req: ContactSummaryRequest) -> Prepared:
    text = user_text(req)
    call = ModelCall(system=prompt.SYSTEM, contents=[text_message(text)], temperature=0.2)
    return Prepared(call=call, trace_input={"text": text}, known_names=tuple(req.known_names))


def parse(_: ContactSummaryRequest, result: GenerationResult) -> dict[str, Any]:
    return {"summary": result.text.strip()[:SUMMARY_MAX]}
